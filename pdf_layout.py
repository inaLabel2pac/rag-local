"""Local PDF provenance/assets. PyMuPDF is optional; pypdf origins are not glyph boxes."""
import hashlib
import math
from pathlib import Path
import shutil
import subprocess
import tempfile

MAX_ASSETS = 200


def quote_regions(path, page_number, text):
    try:
        import fitz
    except ImportError:
        return []
    with fitz.open(str(path)) as document:
        page = document[page_number - 1]
        candidates = [" ".join(text.split())[:3000]]
        candidates.extend(line.strip() for line in text.splitlines() if 20 <= len(line.strip()) <= 500)
        for candidate in candidates[:6]:
            rectangles = page.search_for(candidate)
            if rectangles:
                return [{"page": page_number, "text": candidate, "bbox": list(rectangle * page.rotation_matrix),
                         "precision": "search_match"} for rectangle in rectangles[:100]]
    return []


def _asset(root, digest, page, kind, data, extension="png", bbox=None, caption=""):
    if not data or len(data) > 50 * 1024 * 1024:
        return None
    identifier = hashlib.sha256(digest.encode() + str(page).encode() + kind.encode() + data).hexdigest()
    relative = Path(digest) / f"{identifier}.{extension}"
    destination = root / relative
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not destination.exists():
        destination.write_bytes(data)
    return {"id": identifier, "page": page, "kind": kind, "path": relative.as_posix(),
            "bbox": bbox, "caption": caption, "sha256": hashlib.sha256(data).hexdigest()}


def collect_layout(path, root, digest):
    root = Path(root)
    try:
        import fitz
    except ImportError:
        return _pypdf_layout(path, root, digest)
    blocks, assets, pages = [], [], []
    with fitz.open(str(path)) as document:
        for number, page in enumerate(document, 1):
            if number > 2000:
                break
            pages.append({"page": number, "width": page.rect.width, "height": page.rect.height})

            def region_png(rectangle):
                rectangle = fitz.Rect(rectangle)
                edge = max(rectangle.width, rectangle.height, 1)
                if not math.isfinite(edge):
                    raise ValueError("Некорректная область PDF")
                scale = min(1, 1800 / edge)
                return page.get_pixmap(matrix=fitz.Matrix(scale, scale), clip=rectangle).tobytes("png")
            for block in page.get_text("blocks"):
                if len(block) > 4 and str(block[4]).strip():
                    blocks.append({"page": number, "text": str(block[4]).strip(),
                                   "bbox": list(fitz.Rect(block[:4]) * page.rotation_matrix), "precision": "text_block"})
            for image in page.get_images(full=True)[:100]:
                if len(assets) >= MAX_ASSETS:
                    break
                try:
                    data = document.extract_image(image[0])
                    extension = data["ext"] if data["ext"] in {"png", "jpeg", "jpg", "webp"} else None
                    for rectangle in page.get_image_rects(image[0])[:max(0, min(20, MAX_ASSETS - len(assets)))]:
                        raw = data["image"] if extension else region_png(rectangle)
                        asset = _asset(root, digest, number, "document_image", raw, extension or "png", list(rectangle * page.rotation_matrix))
                        if asset:
                            assets.append(asset)
                except Exception:
                    continue
            if hasattr(page, "find_tables") and len(assets) < MAX_ASSETS and not page.rotation:
                try:
                    for table in page.find_tables().tables[:30]:
                        if len(assets) >= MAX_ASSETS:
                            break
                        rectangle = table.bbox
                        asset = _asset(root, digest, number, "table_region",
                                       region_png(rectangle), bbox=list(rectangle))
                        if asset:
                            asset["rows"] = table.extract()
                            assets.append(asset)
                except Exception:
                    pass
    return {"backend": "pymupdf", "blocks": blocks, "assets": assets, "pages": pages}


def _pypdf_layout(path, root, digest):
    from pypdf import PdfReader
    blocks, assets, pages = [], [], []
    document = PdfReader(str(path))
    for number, page in enumerate(document.pages, 1):
        if number > 2000:
            break
        width, height = float(page.mediabox.width), float(page.mediabox.height)
        pages.append({"page": number, "width": width, "height": height})

        def visitor(text, cm, tm, font, font_size):
            if not text.strip() or page.rotation:
                return
            x = tm[4] * cm[0] + tm[5] * cm[2] + cm[4]
            y = height - (tm[4] * cm[1] + tm[5] * cm[3] + cm[5])
            if math.isfinite(x) and math.isfinite(y):
                blocks.append({"page": number, "text": text.strip(), "origin": [x, y],
                               "bbox": None, "precision": "text_origin_only"})

        page.extract_text(visitor_text=visitor)
        try:
            for key in list(page.images.keys())[:100]:
                if len(assets) >= MAX_ASSETS:
                    break
                image = page.images[key]
                extension = Path(image.name).suffix.lower().lstrip(".")
                if extension in {"png", "jpeg", "jpg", "webp"}:
                    asset = _asset(root, digest, number, "document_image", image.data, extension)
                    if asset:
                        assets.append(asset)
        except Exception:
            pass
    return {"backend": "pypdf", "blocks": blocks, "assets": assets, "pages": pages}


def render_page(path, page_number):
    if not 1 <= page_number <= 2000:
        raise ValueError("Недопустимая страница")
    try:
        import fitz
    except ImportError:
        renderer = shutil.which("pdftoppm")
        if not renderer:
            raise RuntimeError("Для просмотра страницы нужен PyMuPDF или локальный pdftoppm")
        with tempfile.TemporaryDirectory(prefix="rag-page-") as temporary:
            prefix = Path(temporary) / "page"
            result = subprocess.run([renderer, "-f", str(page_number), "-l", str(page_number), "-singlefile",
                                     "-scale-to", "1800", "-png", str(path), str(prefix)],
                                    capture_output=True, timeout=30, check=False)
            if result.returncode:
                raise RuntimeError("Не удалось отрисовать PDF-страницу")
            return prefix.with_suffix(".png").read_bytes()
    with fitz.open(str(path)) as document:
        page = document[page_number - 1]
        edge = max(page.rect.width, page.rect.height)
        if not math.isfinite(edge) or edge <= 0:
            raise RuntimeError("Некорректный размер PDF-страницы")
        scale = min(1.5, 1800 / edge)
        return page.get_pixmap(matrix=fitz.Matrix(scale, scale)).tobytes("png")
