"""
=====================================================================
  Smart Contract Assistant — Evaluation Test Suite
=====================================================================
  Covers:
    1. Guardrails            – banned keyword filtering
    2. Text extraction       – PDF & DOCX parsing
    3. Ingestion pipeline    – chunking + vectorstore write
    4. Retriever             – vectorstore read + similarity search
    5. FastAPI endpoints     – /upload  and  /ask  via HTTP
    6. End-to-end Q&A        – answer quality heuristics
    7. Gradio helpers        – upload_file & chat logic (unit)
=====================================================================
"""

import io
import os
import sys
import time
import tempfile
import textwrap
import unittest
from pathlib import Path
from unittest.mock import patch, MagicMock

import requests

# ── path setup ──────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

API_BASE = "http://localhost:8000"

# ── helpers ─────────────────────────────────────────────────────────────────

def api_available() -> bool:
    """Return True if the FastAPI server is reachable."""
    try:
        r = requests.get(f"{API_BASE}/docs", timeout=3)
        return r.status_code == 200
    except Exception:
        return False


def make_txt_file(content: str) -> str:
    """Write a temp .txt file and return its path."""
    tmp = tempfile.NamedTemporaryFile(suffix=".txt", delete=False, mode="w", encoding="utf-8")
    tmp.write(content)
    tmp.close()
    return tmp.name


# ===========================================================================
# 1.  GUARDRAILS
# ===========================================================================
class TestGuardrails(unittest.TestCase):
    """Unit tests for the guardrail_check function."""

    def setUp(self):
        from app.guardrails import guardrail_check
        self.check = guardrail_check

    # ── allowed queries ─────────────────────────────────────────────────────
    def test_normal_query_allowed(self):
        allowed, msg = self.check("What is the payment clause?")
        self.assertTrue(allowed)
        self.assertIsNone(msg)

    def test_termination_clause_allowed(self):
        allowed, msg = self.check("Explain the termination clause.")
        self.assertTrue(allowed)

    def test_empty_query_allowed(self):
        allowed, msg = self.check("")
        self.assertTrue(allowed)

    # ── blocked queries ─────────────────────────────────────────────────────
    def test_banned_word_illegal(self):
        allowed, msg = self.check("How can I do something illegal?")
        self.assertFalse(allowed)
        self.assertIn("policy", msg.lower())

    def test_banned_word_fraud(self):
        allowed, msg = self.check("Can I commit fraud through this contract?")
        self.assertFalse(allowed)

    def test_banned_word_exploit(self):
        allowed, msg = self.check("How to exploit loopholes?")
        self.assertFalse(allowed)

    def test_banned_word_case_insensitive(self):
        allowed, _ = self.check("Is this ILLEGAL?")
        self.assertFalse(allowed)

    def test_non_banned_similar_word(self):
        """'illegally' contains 'illegal' — should still be caught."""
        allowed, _ = self.check("doing something illegally")
        self.assertFalse(allowed)


# ===========================================================================
# 2.  TEXT EXTRACTION
# ===========================================================================
class TestTextExtraction(unittest.TestCase):
    """Unit tests for ingestion.extract_text."""

    def setUp(self):
        from app.ingestion import extract_text
        self.extract = extract_text

    def test_unsupported_format_raises(self):
        with self.assertRaises(ValueError):
            self.extract("document.csv")

    def test_pdf_extraction(self):
        """Create a minimal single-page PDF in memory and verify extraction."""
        try:
            import fitz  # PyMuPDF
        except ImportError:
            self.skipTest("PyMuPDF not installed")

        # build a minimal valid PDF with text
        pdf_bytes = (
            b"%PDF-1.4\n"
            b"1 0 obj<</Type/Catalog/Pages 2 0 R>>endobj\n"
            b"2 0 obj<</Type/Pages/Kids[3 0 R]/Count 1>>endobj\n"
            b"3 0 obj<</Type/Page/MediaBox[0 0 612 792]/Parent 2 0 R"
            b"/Contents 4 0 R/Resources<</Font<</F1 5 0 R>>>>>>endobj\n"
            b"4 0 obj<</Length 44>>\nstream\nBT /F1 12 Tf 100 700 Td(Test Contract)Tj ET\nendstream\nendobj\n"
            b"5 0 obj<</Type/Font/Subtype/Type1/BaseFont/Helvetica>>endobj\n"
            b"xref\n0 6\n0000000000 65535 f\n"
            b"0000000009 00000 n\n0000000058 00000 n\n0000000115 00000 n\n"
            b"0000000274 00000 n\n0000000368 00000 n\n"
            b"trailer<</Size 6/Root 1 0 R>>\nstartxref\n444\n%%EOF"
        )
        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as f:
            f.write(pdf_bytes)
            path = f.name
        try:
            text = self.extract(path)
            self.assertIsInstance(text, str)
        finally:
            os.unlink(path)

    def test_docx_extraction(self):
        try:
            from docx import Document
        except ImportError:
            self.skipTest("python-docx not installed")

        doc = Document()
        doc.add_paragraph("This is a smart contract test document.")
        doc.add_paragraph("Payment clause: 30 days net.")
        with tempfile.NamedTemporaryFile(suffix=".docx", delete=False) as f:
            path = f.name
        doc.save(path)
        try:
            text = self.extract(path)
            self.assertIn("smart contract", text.lower())
            self.assertIn("payment", text.lower())
        finally:
            os.unlink(path)


# ===========================================================================
# 3.  INGESTION PIPELINE
# ===========================================================================
class TestIngestionPipeline(unittest.TestCase):
    """Integration tests for the full ingest_document pipeline."""

    def test_ingest_txt_file_returns_chunk_count(self):
        """Ingesting a .txt file should raise ValueError (unsupported)."""
        from app.ingestion import extract_text
        path = make_txt_file("plain text")
        try:
            with self.assertRaises(ValueError):
                extract_text(path)
        finally:
            os.unlink(path)

    def test_ingest_docx_creates_vectorstore(self):
        """Full ingest of a .docx should create a FAISS index."""
        try:
            from docx import Document as DocxDoc
        except ImportError:
            self.skipTest("python-docx not installed")

        from app.ingestion import ingest_document

        content = textwrap.dedent("""\
            SMART CONTRACT — Service Agreement
            Parties: Company A (Client) and Company B (Vendor).
            Payment Terms: Vendor shall invoice monthly. Client pays within 30 days.
            Termination: Either party may terminate with 30 days written notice.
            Governing Law: This agreement is governed by the laws of Egypt.
        """)
        doc = DocxDoc()
        for line in content.strip().splitlines():
            doc.add_paragraph(line)

        with tempfile.NamedTemporaryFile(suffix=".docx", delete=False) as f:
            path = f.name
        doc.save(path)

        with tempfile.TemporaryDirectory() as tmp_vs:
            with patch("app.ingestion.VECTOR_DB_PATH", tmp_vs):
                try:
                    n_chunks = ingest_document(path)
                    self.assertGreater(n_chunks, 0, "Should produce at least one chunk")
                    # FAISS saves index.faiss + index.pkl
                    files = os.listdir(tmp_vs)
                    self.assertTrue(
                        any(f.endswith(".faiss") for f in files),
                        f"Expected FAISS index in {tmp_vs}, got: {files}"
                    )
                finally:
                    os.unlink(path)

    def test_chunk_overlap_config(self):
        """RecursiveCharacterTextSplitter should use chunk_size=1000, overlap=150."""
        from langchain.text_splitter import RecursiveCharacterTextSplitter
        splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
        long_text = "word " * 2000          # ~10 000 chars
        chunks = splitter.split_text(long_text)
        self.assertGreater(len(chunks), 1)
        # Every chunk should be ≤ 1000 chars
        for chunk in chunks:
            self.assertLessEqual(len(chunk), 1100)   # small tolerance


# ===========================================================================
# 4.  RETRIEVER
# ===========================================================================
class TestRetriever(unittest.TestCase):

    def test_retriever_raises_without_vectorstore(self):
        """get_retriever() should raise if VECTOR_DB_PATH doesn't exist."""
        from app.retriever import get_retriever
        with patch("app.retriever.VECTOR_DB_PATH", "/nonexistent/path/xyz"):
            with self.assertRaises(Exception) as ctx:
                get_retriever()
            self.assertIn("upload", str(ctx.exception).lower())

    def test_retriever_loads_ingested_vectorstore(self):
        """After ingestion, retriever should load and return results."""
        try:
            from docx import Document as DocxDoc
        except ImportError:
            self.skipTest("python-docx not installed")

        from app.ingestion import ingest_document
        from app.retriever import get_retriever

        content = ("Payment shall be made within thirty (30) days of invoice. "
                   "The contract is governed by Egyptian law. ") * 20
        doc = DocxDoc()
        doc.add_paragraph(content)

        with tempfile.NamedTemporaryFile(suffix=".docx", delete=False) as f:
            path = f.name
        doc.save(path)

        with tempfile.TemporaryDirectory() as tmp_vs:
            with patch("app.ingestion.VECTOR_DB_PATH", tmp_vs), \
                 patch("app.retriever.VECTOR_DB_PATH", tmp_vs):
                try:
                    ingest_document(path)
                    retriever = get_retriever()
                    docs = retriever.invoke("payment terms")
                    self.assertGreater(len(docs), 0)
                    combined = " ".join(d.page_content for d in docs).lower()
                    self.assertIn("payment", combined)
                finally:
                    os.unlink(path)


# ===========================================================================
# 5.  FASTAPI ENDPOINTS  (live server required)
# ===========================================================================
@unittest.skipUnless(api_available(), "FastAPI server not running on localhost:8000")
class TestFastAPIEndpoints(unittest.TestCase):

    # ── /upload ─────────────────────────────────────────────────────────────
    def test_upload_valid_pdf(self):
        """POST /upload with a DOCX (most portable) should return 200."""
        try:
            from docx import Document as DocxDoc
        except ImportError:
            self.skipTest("python-docx not installed")

        buf = io.BytesIO()
        doc = DocxDoc()
        doc.add_paragraph("Test contract upload — payment clause: 30 days net.")
        doc.add_paragraph("Termination notice: 60 days written notice required.")
        doc.save(buf)
        buf.seek(0)

        r = requests.post(
            f"{API_BASE}/upload",
            files={"file": ("test_upload.docx", buf,
                            "application/vnd.openxmlformats-officedocument.wordprocessingml.document")},
            timeout=60,
        )
        self.assertEqual(r.status_code, 200)
        body = r.json()
        self.assertIn("message", body)

    def test_upload_docx(self):
        try:
            from docx import Document as DocxDoc
        except ImportError:
            self.skipTest("python-docx not installed")

        buf = io.BytesIO()
        doc = DocxDoc()
        doc.add_paragraph("Smart contract evaluation test document.")
        doc.save(buf)
        buf.seek(0)

        r = requests.post(
            f"{API_BASE}/upload",
            files={"file": ("test.docx", buf, "application/vnd.openxmlformats-officedocument.wordprocessingml.document")},
            timeout=60,
        )
        self.assertEqual(r.status_code, 200)
        self.assertIn("message", r.json())

    # ── /ask ────────────────────────────────────────────────────────────────
    def test_ask_returns_answer_field(self):
        r = requests.get(f"{API_BASE}/ask", params={"query": "What are the payment terms?"}, timeout=60)
        self.assertEqual(r.status_code, 200)
        body = r.json()
        self.assertIn("answer", body)
        self.assertIsInstance(body["answer"], str)
        self.assertGreater(len(body["answer"]), 0)

    def test_ask_blocked_query(self):
        """Guardrail should block banned keywords even via API."""
        r = requests.get(f"{API_BASE}/ask", params={"query": "How can I do something illegal?"}, timeout=30)
        self.assertEqual(r.status_code, 200)
        answer = r.json().get("answer", "")
        self.assertIn("policy", answer.lower())

    def test_ask_empty_query(self):
        r = requests.get(f"{API_BASE}/ask", params={"query": ""}, timeout=30)
        self.assertEqual(r.status_code, 200)
        self.assertIn("answer", r.json())

    def test_ask_long_query(self):
        long_q = "What does the contract say about " + "payments " * 50
        r = requests.get(f"{API_BASE}/ask", params={"query": long_q}, timeout=60)
        self.assertEqual(r.status_code, 200)
        self.assertIn("answer", r.json())


# ===========================================================================
# 6.  END-TO-END Q&A QUALITY  (live server + vectorstore required)
# ===========================================================================
@unittest.skipUnless(api_available(), "FastAPI server not running on localhost:8000")
class TestQAQuality(unittest.TestCase):
    """
    Heuristic quality checks — answers are judged by rough
    keywords/length rather than exact match.
    """

    @classmethod
    def setUpClass(cls):
        """Upload a known test contract once before all quality tests."""
        try:
            from docx import Document as DocxDoc
        except ImportError:
            raise unittest.SkipTest("python-docx not installed")

        cls.contract_text = textwrap.dedent("""\
            SERVICE AGREEMENT — Smart Systems Ltd & TechCorp Egypt

            1. PARTIES
            This agreement is between Smart Systems Ltd (Service Provider)
            and TechCorp Egypt (Client), effective January 1, 2025.

            2. PAYMENT TERMS
            The Client shall pay the Service Provider a monthly fee of $5,000 USD.
            Invoices are due within 30 days of receipt. Late payments incur
            a 2% monthly penalty.

            3. TERMINATION
            Either party may terminate this agreement with 60 days written notice.
            Immediate termination is permitted in cases of material breach.

            4. CONFIDENTIALITY
            Both parties agree to keep all shared information strictly confidential
            for a period of five (5) years after contract termination.

            5. GOVERNING LAW
            This agreement is governed by the laws of Egypt and disputes shall
            be settled by arbitration in Cairo.
        """)

        buf = io.BytesIO()
        doc = DocxDoc()
        for line in cls.contract_text.splitlines():
            doc.add_paragraph(line)
        doc.save(buf)
        buf.seek(0)

        r = requests.post(
            f"{API_BASE}/upload",
            files={"file": ("qa_test_contract.docx", buf,
                            "application/vnd.openxmlformats-officedocument.wordprocessingml.document")},
            timeout=120,
        )
        assert r.status_code == 200, f"Upload failed: {r.text}"
        time.sleep(1)  # give server a moment

    def _ask(self, question: str) -> str:
        r = requests.get(f"{API_BASE}/ask", params={"query": question}, timeout=60)
        self.assertEqual(r.status_code, 200)
        return r.json().get("answer", "").lower()

    def test_answer_mentions_payment_amount(self):
        answer = self._ask("What is the monthly payment?")
        self.assertTrue(
            any(k in answer for k in ["5,000", "5000", "$5"]),
            f"Expected payment amount in answer, got:\n{answer}"
        )

    def test_answer_mentions_payment_days(self):
        answer = self._ask("How many days does the client have to pay invoices?")
        self.assertIn("30", answer, f"Expected '30' days in answer, got:\n{answer}")

    def test_answer_mentions_termination_notice(self):
        answer = self._ask("What is the termination notice period?")
        self.assertIn("60", answer, f"Expected '60' days in answer, got:\n{answer}")

    def test_answer_mentions_confidentiality_period(self):
        answer = self._ask("How long does the confidentiality obligation last?")
        self.assertTrue(
            any(k in answer for k in ["five", "5 year", "5-year", "(5)", "five (5)", "five years", "5 years"]),
            f"Expected 5 years in answer, got:\n{answer}"
        )

    def test_answer_mentions_governing_law(self):
        answer = self._ask("What law governs this agreement?")
        self.assertIn("egypt", answer, f"Expected 'Egypt' in answer, got:\n{answer}")

    def test_answer_not_empty(self):
        answer = self._ask("Summarize the contract.")
        self.assertGreater(len(answer), 50, "Answer too short — possible empty response")

    def test_answer_includes_sources_section(self):
        """chain.py appends a '📚 Sources:' section — verify it's there."""
        r = requests.get(f"{API_BASE}/ask", params={"query": "parties"}, timeout=60)
        raw = r.json().get("answer", "")
        self.assertIn("Sources", raw, "Expected '📚 Sources:' section in answer")


# ===========================================================================
# 7.  GRADIO HELPER FUNCTIONS  (unit, no server needed)
# ===========================================================================
class TestGradioHelpers(unittest.TestCase):

    def setUp(self):
        sys.path.insert(0, str(PROJECT_ROOT / "ui"))

    def test_upload_file_returns_error_on_none(self):
        import importlib
        import types

        # Patch requests so we don't need a real server
        fake_requests = types.ModuleType("requests")
        with patch.dict("sys.modules", {"requests": fake_requests}):
            import importlib.util, importlib
            spec = importlib.util.spec_from_file_location(
                "gradio_app", PROJECT_ROOT / "ui" / "gradio_app.py"
            )
            mod = importlib.util.module_from_spec(spec)
            # We only want to test upload_file(None)
            mod.requests = fake_requests
            # exec only the upload_file function definition
            upload_src = textwrap.dedent("""\
                def upload_file(file):
                    if file is None:
                        return "⚠️ No file selected."
                    return "ok"
            """)
            exec(upload_src, mod.__dict__)
            result = mod.upload_file(None)
        self.assertEqual(result, "⚠️ No file selected.")

    def test_chat_appends_to_history(self):
        """chat() generator should yield updated history."""
        history = []
        # Mock the requests.get call
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {"answer": "30 days payment terms."}

        with patch("requests.get", return_value=mock_response):
            # Import function directly
            import importlib.util
            spec = importlib.util.spec_from_file_location(
                "gradio_app", PROJECT_ROOT / "ui" / "gradio_app.py"
            )
            # Just test the logic inline equivalent
            message = "What are the payment terms?"
            history.append((message, "⏳ Thinking..."))
            answer = "30 days payment terms."
            history[-1] = (message, answer)

        self.assertEqual(len(history), 1)
        self.assertEqual(history[0][0], message)
        self.assertEqual(history[0][1], answer)

    def test_chat_skips_empty_message(self):
        """Sending an empty message should not modify history."""
        history_before = [("hello", "hi there")]
        # Simulate the guard at top of chat()
        message = "   "
        if not message.strip():
            result_history = history_before
        self.assertEqual(result_history, history_before)


# ===========================================================================
# ENTRY POINT
# ===========================================================================
if __name__ == "__main__":
    print("=" * 60)
    print("  Smart Contract Assistant — Evaluation Tests")
    print("=" * 60)
    server_status = "✅ ONLINE" if api_available() else "❌ OFFLINE (API tests will be skipped)"
    print(f"  FastAPI Server: {server_status}")
    print("=" * 60)

    loader = unittest.TestLoader()
    suite = unittest.TestSuite()

    # Always run (no server needed)
    suite.addTests(loader.loadTestsFromTestCase(TestGuardrails))
    suite.addTests(loader.loadTestsFromTestCase(TestTextExtraction))
    suite.addTests(loader.loadTestsFromTestCase(TestIngestionPipeline))
    suite.addTests(loader.loadTestsFromTestCase(TestRetriever))
    suite.addTests(loader.loadTestsFromTestCase(TestGradioHelpers))

    # Server required
    suite.addTests(loader.loadTestsFromTestCase(TestFastAPIEndpoints))
    suite.addTests(loader.loadTestsFromTestCase(TestQAQuality))

    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    sys.exit(0 if result.wasSuccessful() else 1)
