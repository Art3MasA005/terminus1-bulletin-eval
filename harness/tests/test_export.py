from t1eval.export import redact_hits


def test_redaction_flags_contacts_ids_and_terms():
    text = "Mail info@example.edu or call +880 1712-345678; ID 202310045; see GUB notice."
    hits = redact_hits(text, terms=["GUB"])
    assert any(h.startswith("email:") for h in hits)
    assert any(h.startswith("phone:") for h in hits)
    assert "id:202310045" in hits
    assert "term:GUB" in hits


def test_redaction_reads_bangla_digits_and_passes_clean_text():
    assert any(h.startswith("phone:") for h in redact_hits("ফোন ০১৭১২৩৪৫৬৭৮", terms=[]))
    assert redact_hits("The exam starts on 5 September 2026 [1].", terms=["GUB"]) == []
