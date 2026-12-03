import io
import unittest
import zipfile

from web import validate_uploaded_content


class UploadSecurityTests(unittest.TestCase):
    def test_pdf_and_image_signatures_must_match_extension(self):
        validate_uploaded_content("scan.pdf", b"%PDF-1.7\n")
        validate_uploaded_content("image.png", b"\x89PNG\r\n\x1a\n...")
        with self.assertRaises(ValueError):
            validate_uploaded_content("fake.pdf", b"<html>not a PDF</html>")
        with self.assertRaises(ValueError):
            validate_uploaded_content("fake.png", b"MZ executable")

    def test_text_upload_rejects_binary_nul_bytes(self):
        validate_uploaded_content("notes.txt", "Текст документа".encode("utf-8"))
        with self.assertRaises(ValueError):
            validate_uploaded_content("notes.txt", b"\x00\x01binary")

    def test_office_upload_requires_expected_archive_members(self):
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w") as archive:
            archive.writestr("[Content_Types].xml", "types")
            archive.writestr("word/document.xml", "document")
        validate_uploaded_content("manual.docx", buffer.getvalue())
        with self.assertRaises(ValueError):
            validate_uploaded_content("manual.xlsx", buffer.getvalue())

    def test_office_archive_path_traversal_is_rejected(self):
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w") as archive:
            archive.writestr("[Content_Types].xml", "types")
            archive.writestr("word/document.xml", "document")
            archive.writestr("../outside.xml", "bad")
        with self.assertRaises(ValueError):
            validate_uploaded_content("manual.docx", buffer.getvalue())

    def test_corrupt_office_archive_is_rejected(self):
        with self.assertRaises(ValueError):
            validate_uploaded_content("manual.docx", b"not a zip file")


if __name__ == "__main__":
    unittest.main()
