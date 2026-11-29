from server.indexer import chunk_document, load_text_files
from server.config import CONFIG


def test_every_file_is_split_into_titled_sections_with_metadata():
    files = load_text_files(CONFIG["documents_path"])
    assert len(files) == 7
    for f in files:
        chunks = chunk_document(f["filename"], f["content"])
        assert len(chunks) >= 3
        for c in chunks:
            assert c["metadata"]["source"] == f["filename"]
            assert c["text"].startswith("The Wandering Kettle")        # title repeated so a chunk stands alone
            assert c["metadata"]["section"] in c["text"]


def test_known_section_content():
    faq = next(f for f in load_text_files(CONFIG["documents_path"]) if f["filename"] == "faq.txt")
    animals = next(c for c in chunk_document("faq.txt", faq["content"]) if c["metadata"]["section"] == "ANIMALS")
    assert "terrace" in animals["text"] and "Payment" not in animals["text"]
