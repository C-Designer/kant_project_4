from research.evaluation.dev330 import DEV, read, service_cases


def test_dev330_manifest_and_inputs():
    cases = list(service_cases())
    ids = [r["question_id"] for r in read(DEV)] + [r[0] for r in cases]
    assert len(set(ids)) == len(ids) == 330
    assert [c[1] for c in cases] == ["post", "reply", "reply"] * 5
    for post, a, b in zip(cases[::3], cases[1::3], cases[2::3], strict=True):
        p, x, y = (r[2] for r in (post, a, b))
        assert p["target"] == p["post"] == x["post"] == y["post"]
        assert p["parent"] is None and not p["recent"]
        assert x["recent"] == [x["parent"], y["parent"]]
        assert x["parent"] != y["parent"] and a[3] != b[3]
        assert set(x) == set(y) == {"post", "parent", "recent", "target", "evidence"}
        assert {k for k in x if x[k] != y[k]} == {"parent"}
        assert all(r[3].strip() for r in (post, a, b))
