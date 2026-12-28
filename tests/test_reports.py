from stock_scanner.pipeline import reports


def test_throttling_is_not_mistaken_for_no_reports(tmp_path):
    calls = []

    def get(ticker, limit=3):
        calls.append(ticker)
        full = len(calls) <= limit and ticker != "EMPTY"
        return {"ticker": ticker, "fetched": "2026-01-01", "currency": "IDR" if full else None,
                "annual": {"2025-12-31": {"net_income": 1.0}} if full else {}}
    left = reports.download(["A", "EMPTY", "B", "C"], tmp_path, pause=0, get=get)
    assert left == ["B", "C"]                             # EMPTY was confirmed, then Yahoo went quiet
    assert sorted(p.stem for p in tmp_path.glob("*.json")) == ["A", "EMPTY"]
    calls.clear()
    assert reports.download(["A", "B", "C"], tmp_path, pause=0, get=get) == []
    assert calls == ["B", "C"]
