#rag_engine.py
import asyncio
import os
import requests
from bs4 import BeautifulSoup
import re
import json
from urllib.parse import urljoin, urlparse, parse_qs
from typing import Dict, List, Optional, Tuple
from datetime import datetime
import logging

from backend.app.vector_store import get_vector_store
from backend.app.models import LaptopSpecs, LaptopSetup
from backend.app.database import SessionLocal

logger = logging.getLogger(__name__)


MANUFACTURER_DOMAINS = {
    "acer": ("acer.com",),
    "apple": ("apple.com",),
    "asus": ("asus.com",),
    "dell": ("dell.com", "delltechnologies.com"),
    "hp": ("hp.com",),
    "hewlett packard": ("hp.com",),
    "lenovo": ("lenovo.com",),
    "microsoft": ("microsoft.com",),
    "msi": ("msi.com",),
    "samsung": ("samsung.com",),
}


class DocumentationUnavailable(Exception):
    pass


def official_url(url: str, brand: str) -> bool:
    try:
        parsed = urlparse(url)
        host = parsed.hostname or ""
        return (
            parsed.scheme == "https"
            and parsed.port in (None, 443)
            and parsed.username is None
            and any(host == domain or host.endswith("." + domain)
                    for domain in MANUFACTURER_DOMAINS.get(brand.casefold().strip(), ()))
        )
    except ValueError:
        return False


def model_matches(model: str, text: str) -> bool:
    tokens = re.findall(r"[a-z0-9]+", model.casefold())
    if not tokens:
        return False
    pattern = r"(?<![a-z0-9])" + r"[\W_]*".join(map(re.escape, tokens)) + r"(?![a-z0-9])"
    return bool(re.search(pattern, text.casefold()))


class RAGEngine:
    def __init__(self):
        self.headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
        }
    
    async def ingest_laptop_specs(self, brand: str, model_name: str, user_id: int) -> Dict:
        """
        Main entry point: Fetch laptop specs from web sources and store in vector DB
        
        Args:
            brand: Laptop brand (e.g., "Dell", "Lenovo")
            model_name: Model name/number (e.g., "XPS 15 9520")
            user_id: User ID for database association
        
        Returns:
            Dict with ingestion results
        """
        try:
            search_results = await self._search_laptop_documentation(brand, model_name)
            scraped_data = await self._scrape_specs_from_sources(search_results)
            structured_specs = self._parse_specs(scraped_data, brand, model_name)
            core_fields = ("cpu", "gpu", "ram", "storage", "display", "os")
            if not any(structured_specs[field] for field in (*core_fields, "ports")):
                raise DocumentationUnavailable("No matching manufacturer specifications were found.")

            db = SessionLocal()
            try:
                # Get or create the user's single laptop setup
                laptop_setup = db.query(LaptopSetup).filter(
                    LaptopSetup.user_id == user_id
                ).with_for_update().first()
                
                if not laptop_setup or (laptop_setup.brand, laptop_setup.model) != (brand, model_name):
                    raise DocumentationUnavailable("The registered laptop changed. Refresh and try again.")

                # Create or update laptop specs
                specs = db.query(LaptopSpecs).filter(
                    LaptopSpecs.laptop_setup_id == laptop_setup.id
                ).first()
                
                if not specs:
                    specs = LaptopSpecs(laptop_setup_id=laptop_setup.id)
                    db.add(specs)
                
                for field in core_fields:
                    if structured_specs[field]:
                        setattr(specs, field, structured_specs[field])
                if structured_specs["ports"]:
                    specs.ports = json.dumps(structured_specs["ports"])
                if structured_specs["image_url"]:
                    specs.image_url = structured_specs["image_url"]
                specs.source_urls = json.dumps(structured_specs["source_urls"])
                specs.updated_at = datetime.utcnow()
                
                db.commit()
                db.refresh(specs)
                
                await asyncio.to_thread(self._index_sources, scraped_data, brand, model_name)
                return {
                    "message": "Laptop specs ingested successfully",
                    "laptop_setup_id": laptop_setup.id,
                    "specs": specs,
                    "sources_found": len(scraped_data)
                }
                
            finally:
                db.close()
                
        except Exception as e:
            logger.error(f"Error ingesting laptop specs: {e}")
            raise
    
    async def _search_laptop_documentation(self, brand: str, model_name: str) -> List[Dict]:
        return await asyncio.to_thread(self._search, brand, model_name)

    def _search(self, brand: str, model_name: str) -> List[Dict]:
        domains = MANUFACTURER_DOMAINS.get(brand.casefold().strip(), ())
        if not domains:
            return []

        query = f'site:{domains[0]} "{model_name}" {brand} specifications'
        candidates = []
        brave_key = os.getenv("BRAVE_SEARCH_API_KEY")
        if brave_key:
            try:
                response = requests.get(
                    "https://api.search.brave.com/res/v1/web/search",
                    params={"q": query, "count": 10},
                    headers={"X-Subscription-Token": brave_key},
                    timeout=8,
                    allow_redirects=False,
                )
                response.raise_for_status()
                candidates.extend((item["url"], item["title"])
                                  for item in response.json().get("web", {}).get("results", [])
                                  if item.get("url") and item.get("title"))
            except (requests.RequestException, ValueError):
                logger.warning("Brave laptop search unavailable")

        if not any(official_url(url, brand) for url, _ in candidates):
            for endpoint, selector in (
                ("https://html.duckduckgo.com/html/", "a.result__a"),
                ("https://lite.duckduckgo.com/lite/", "a.result-link"),
            ):
                try:
                    response = requests.get(endpoint, params={"q": query}, headers=self.headers, timeout=6)
                    if response.status_code != 200:
                        continue
                    for anchor in BeautifulSoup(response.text, "html.parser").select(selector):
                        url = self._normalize_result_url(anchor.get("href", ""))
                        if url:
                            candidates.append((url, anchor.get_text(" ", strip=True)))
                    if any(official_url(url, brand) for url, _ in candidates):
                        break
                except requests.RequestException:
                    logger.warning("DuckDuckGo laptop search unavailable")

        if domains[0] == "dell.com":
            # Dell publishes model-specific support URLs with a product slug.
            model = re.sub(r"^dell\s+", "", model_name.casefold())
            slug = re.sub(r"[^a-z0-9]+", "-", model).strip("-")
            if slug:
                candidates.append((
                    f"https://www.dell.com/support/product-details/en-us/product/{slug}-laptop/resources/manuals",
                    model_name,
                ))

        sources = {}
        for url, title in candidates:
            if official_url(url, brand):
                sources.setdefault(url, {"url": url, "title": title, "brand": brand, "model": model_name})
        return list(sources.values())[:5]

    @staticmethod
    def _normalize_result_url(href: str) -> Optional[str]:
        parsed = urlparse(urljoin("https://duckduckgo.com/", href.strip()))
        if parsed.hostname in ("duckduckgo.com", "html.duckduckgo.com", "lite.duckduckgo.com"):
            return parse_qs(parsed.query).get("uddg", [None])[0] if parsed.path == "/l/" else None
        return parsed.geturl()

    async def _scrape_specs_from_sources(self, sources: List[Dict]) -> List[Dict]:
        pages = await asyncio.gather(*(asyncio.to_thread(self._scrape_source, source) for source in sources))
        usable = [page for page in pages if page]
        visited = {page["url"] for page in usable}
        linked = {}
        for page in usable:
            for candidate in page["linked_sources"]:
                if candidate["url"] not in visited:
                    linked.setdefault(candidate["url"], candidate)
        if linked:
            documents = await asyncio.gather(*(
                asyncio.to_thread(self._scrape_source, source)
                for source in list(linked.values())[:3]
            ))
            usable.extend(page for page in documents if page)
        return usable

    def _scrape_source(self, source: Dict) -> Optional[Dict]:
        url = source["url"]
        brand = source["brand"]
        try:
            for _ in range(4):
                if not official_url(url, brand):
                    return None
                with requests.get(url, headers=self.headers, timeout=8, stream=True, allow_redirects=False) as response:
                    if response.is_redirect:
                        url = urljoin(url, response.headers["Location"])
                        continue
                    response.raise_for_status()
                    if "html" not in response.headers.get("Content-Type", "").lower():
                        return None
                    body = bytearray()
                    for chunk in response.iter_content(chunk_size=32768):
                        body.extend(chunk)
                        if len(body) >= 2_000_000:
                            break
                break
            else:
                return None
        except requests.RequestException:
            logger.info("Manufacturer page unavailable: %s", url)
            return None

        soup = BeautifulSoup(bytes(body), "html.parser")
        headings = " ".join(tag.get_text(" ", strip=True) for tag in soup.select("title, h1"))
        if not model_matches(source["model"], headings):
            return None
        for tag in soup.select("script, style, nav, header, footer, noscript"):
            tag.decompose()
        main = soup.select_one("main, article, [role=main]") or soup
        linked_sources = []
        for link in main.select("a[href]"):
            label = link.get_text(" ", strip=True)
            target = urljoin(url, link["href"])
            if (
                re.search(r"specifications|service manual", label, re.IGNORECASE)
                and model_matches(source["model"], label)
                and official_url(target, brand)
                and not urlparse(target).path.lower().endswith(".pdf")
            ):
                linked_sources.append({**source, "url": target, "title": label})
        image_url = None
        # Only use a product-tagged image. Site banners are frequently in og:image.
        if soup.select_one('meta[property="og:type"][content="product"]'):
            image = soup.select_one('meta[property="og:image"][content]')
            if image:
                candidate = urljoin(url, image["content"])
                if official_url(candidate, brand):
                    image_url = candidate
        return {"url": url, "title": headings, "content": main.get_text(" ", strip=True)[:16000],
                "image_url": image_url, "linked_sources": linked_sources}

    def _parse_specs(self, scraped_data: List[Dict], brand: str, model_name: str) -> Dict:
        """Parse structured specs from scraped text using regex patterns"""
        combined_text = ' '.join([d['content'] for d in scraped_data])
        
        specs = {
            'brand': brand,
            'model': model_name,
            'cpu': self._extract_cpu(combined_text),
            'gpu': self._extract_gpu(combined_text),
            'ram': self._extract_ram(combined_text),
            'storage': self._extract_storage(combined_text),
            'display': self._extract_display(combined_text),
            'ports': self._extract_ports(combined_text),
            'os': self._extract_os(combined_text),
            'known_issues': self._extract_known_issues(combined_text),
            'image_url': next((item.get('image_url') for item in scraped_data if item.get('image_url')), None),
            'source_urls': list(dict.fromkeys(d['url'] for d in scraped_data))
        }
        
        return specs
    
    def _extract_cpu(self, text: str) -> Optional[str]:
        """Extract CPU information"""
        patterns = [
            r'(Intel\s+Core\s+i[3579]-\d+\w*(?:\s+Processor)?)',
            r'(AMD\s+Ryzen\s+[3579]\s+\d+\w*)',
            r'(Intel\s+Core\s+i[3579]\s+\d+\w*)',
            r'(Apple\s+M\d+(?:\s+(?:Pro|Max|Ultra))?\s+chip)',
            r'(Intel\s+Core\s+Ultra\s+[579]\s+\d+\w*)',
        ]
        for pattern in patterns:
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                return match.group(1)
        return None
    
    def _extract_gpu(self, text: str) -> Optional[str]:
        """Extract GPU information"""
        patterns = [
            r'(NVIDIA\s+(?:GeForce\s+)?RTX\s+\d+\w*)',
            r'(NVIDIA\s+(?:GeForce\s+)?GTX\s+\d+\w*)',
            r'(AMD\s+Radeon\s+\w+)',
            r'(Intel\s+UHD\s+Graphics\s+\d+)',
            r'(Intel\s+Iris\s+Xe\s+Graphics)',
            r'(Apple\s+GPU)',
        ]
        for pattern in patterns:
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                return match.group(1)
        return None
    
    def _extract_ram(self, text: str) -> Optional[str]:
        """Extract RAM information"""
        patterns = [
            r'(\d+\s*GB\s+(?:DDR[45]|LPDDR[45]|DDR5)\s+RAM)',
            r'(\d+\s*GB\s+(?:DDR[45]|LPDDR[45]))',
            r'(\d+\s*GB\s+memory)',
            r'(\d+\s*GB\s+RAM)',
        ]
        for pattern in patterns:
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                return match.group(1)
        return None
    
    def _extract_storage(self, text: str) -> Optional[str]:
        """Extract storage information"""
        patterns = [
            r'(\d+\s*(?:GB|TB)\s+(?:SSD|NVMe|PCIe|storage))',
            r'(\d+\s*(?:GB|TB)\s+(?:solid state drive|hard drive))',
        ]
        for pattern in patterns:
            match = re.search(pattern, text, re.IGNORECASE | re.DOTALL)
            if match:
                value = match.group(1)
                if 'nvme' in value.lower() and 'ssd' not in value.lower():
                    return f'{value} SSD'
                return value
        return None
    
    def _extract_display(self, text: str) -> Optional[str]:
        """Extract display information"""
        patterns = [
            r'(\d+\.?\d*"\s+(?:FHD|UHD|4K|HD|IPS|OLED).*?display)',
            r'(\d+\.?\d*"\s+(?:FHD|UHD|4K|HD|IPS|OLED))',
            r'(\d+\.?\d*\s*inch\s+.*?display)',
            r'(\d+\s*x\s*\d+\s+resolution)',
        ]
        for pattern in patterns:
            match = re.search(pattern, text, re.IGNORECASE | re.DOTALL)
            if match:
                return match.group(1)[:100]  # Limit length
        return None
    
    def _extract_ports(self, text: str) -> List[str]:
        """Extract port information"""
        ports = []
        port_patterns = [
            r'USB-C\s*(?:Thunderbolt)?',
            r'USB-A\s*\d+\.?\d*',
            r'HDMI\s*\d+\.?\d*',
            r'SD\s*card\s*reader',
            r'3\.5mm\s*audio\s*jack',
            r'Ethernet',
            r'Thunderbolt\s*\d+',
        ]
        
        for pattern in port_patterns:
            matches = re.findall(pattern, text, re.IGNORECASE)
            ports.extend([m.strip() for m in matches])
        
        return list(set(ports))[:10]  # Return unique ports, max 10
    
    def _extract_os(self, text: str) -> Optional[str]:
        """Extract operating system information"""
        patterns = [
            r'(Windows\s+\d+\s*(?:Pro|Home)?)',
            r'(macOS\s+\w+)',
            r'(Linux\s+\w+)',
            r'(Chrome\s*OS)',
        ]
        for pattern in patterns:
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                return match.group(1)
        return None
    
    def _extract_known_issues(self, text: str) -> List[str]:
        """Extract known issues from reviews and forums"""
        issues = []
        issue_keywords = [
            'problem', 'issue', 'defect', 'recall', 'battery drain',
            'overheating', 'fan noise', 'display flicker', 'wifi issue',
            'bluetooth issue', 'keyboard problem', 'touchpad issue'
        ]
        
        sentences = re.split(r'[.!?]', text)
        for sentence in sentences:
            if any(keyword in sentence.lower() for keyword in issue_keywords):
                issue = sentence.strip()
                if 20 < len(issue) < 200:  # Reasonable length
                    issues.append(issue)
        
        return issues[:5]  # Return top 5 issues
    
    def _index_sources(self, sources: List[Dict], brand: str, model_name: str):
        try:
            store = get_vector_store()
            for source in sources:
                for offset in range(0, len(source["content"]), 1600):
                    chunk_id = json.dumps([brand, model_name, source["url"], offset])
                    store.add_documentation_chunk(
                        chunk_id=chunk_id,
                        text=f"{source['title']} — {source['content'][offset:offset + 1800]}",
                        metadata={
                            "chunk_id": chunk_id, "brand": brand, "model": model_name,
                            "section": "manufacturer documentation",
                            "source_urls": json.dumps([source["url"]]),
                        },
                    )
        except Exception:
            logger.exception("Verified laptop specs were saved, but documentation indexing failed")

    def get_laptop_context(self, brand: str, model_name: str, query: str = "") -> str:
        """
        Retrieve relevant context for a laptop model from vector DB
        
        Args:
            brand: Laptop brand
            model_name: Model name
            query: Optional query to filter relevant chunks
        
        Returns:
            Formatted context string for AI prompt
        """
        chunks = get_vector_store().get_chunks_by_laptop(brand, model_name, n_results=5)
        
        if not chunks:
            return f"No specific documentation found for {brand} {model_name}."
        
        context_parts = [f"Documentation for {brand} {model_name}:\n"]
        for i, chunk in enumerate(chunks, 1):
            context_parts.append(f"{i}. [{chunk['metadata']['section'].upper()}] {chunk['text']}")
            if chunk['metadata'].get('source_urls'):
                source_urls = json.loads(chunk['metadata']['source_urls'])
                if source_urls:
                    context_parts.append(f"   Source: {source_urls[0]}")
        
        return "\n".join(context_parts)


# Global instance
_rag_engine_instance = None

def get_rag_engine() -> RAGEngine:
    """Get or create the global RAG engine instance"""
    global _rag_engine_instance
    if _rag_engine_instance is None:
        _rag_engine_instance = RAGEngine()
    return _rag_engine_instance
