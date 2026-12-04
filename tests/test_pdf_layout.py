import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from pypdf import PdfWriter
from pypdf.generic import DictionaryObject, NameObject, DecodedStreamObject, NumberObject

from check_offline import sha256_file
from evidence_inspector import inspect_evidence
from pdf_layout import collect_layout


class PDFLayoutTests(unittest.TestCase):
    def test_embedded_image_is_extracted_as_local_asset(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "image.pdf"
            writer = PdfWriter()
            page = writer.add_blank_page(width=200, height=200)
            image = DecodedStreamObject()
            image.set_data(bytes([255, 0, 0]))
            image.update({NameObject("/Type"): NameObject("/XObject"), NameObject("/Subtype"): NameObject("/Image"),
                          NameObject("/Width"): NumberObject(1), NameObject("/Height"): NumberObject(1),
                          NameObject("/ColorSpace"): NameObject("/DeviceRGB"), NameObject("/BitsPerComponent"): NumberObject(8)})
            page[NameObject("/Resources")] = DictionaryObject({NameObject("/XObject"): DictionaryObject({
                NameObject("/Im0"): writer._add_object(image)})})
            content = DecodedStreamObject(); content.set_data(b"q 50 0 0 50 20 20 cm /Im0 Do Q")
            page[NameObject("/Contents")] = writer._add_object(content)
            writer.write(path)
            with patch.dict("sys.modules", {"fitz": None}):
                layout = collect_layout(path, root / "assets", sha256_file(path))
            self.assertTrue(layout["assets"])
            asset = layout["assets"][0]
            self.assertEqual(asset["kind"], "document_image")
            extracted = root / "assets" / asset["path"]
            self.assertTrue(extracted.is_file())
            self.assertEqual(sha256_file(extracted), asset["sha256"])

    def test_real_pdf_text_origin_is_stored_without_inventing_glyph_bounds(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "manual.pdf"
            writer = PdfWriter()
            page = writer.add_blank_page(width=300, height=300)
            font = DictionaryObject({NameObject("/Type"): NameObject("/Font"),
                                     NameObject("/Subtype"): NameObject("/Type1"),
                                     NameObject("/BaseFont"): NameObject("/Helvetica")})
            page[NameObject("/Resources")] = DictionaryObject({NameObject("/Font"): DictionaryObject({
                NameObject("/F1"): writer._add_object(font)})})
            stream = DecodedStreamObject()
            stream.set_data(b"BT /F1 12 Tf 30 200 Td (Frequency 50 MHz.) Tj ET")
            page[NameObject("/Contents")] = writer._add_object(stream)
            writer.write(path)
            digest = sha256_file(path)
            with patch.dict("sys.modules", {"fitz": None}):
                layout = collect_layout(path, root / "assets", digest)
            self.assertEqual(layout["backend"], "pypdf")
            block = next(value for value in layout["blocks"] if "Frequency" in value["text"])
            self.assertEqual(block["origin"], [30, 100])
            self.assertIsNone(block["bbox"])
            from types import SimpleNamespace
            searcher = SimpleNamespace(pos={"c": 0}, chunks=[{"source": path.name, "text": "Frequency 50 MHz.", "page": 1}],
                documents=[{"source": path.name, "sha256": digest, "pdf_layout": layout}])
            result = inspect_evidence(searcher, "c", root)
            self.assertTrue(result["coordinates"])
            self.assertEqual(result["page_geometry"]["width"], 300)


if __name__ == "__main__":
    unittest.main()
