#!/usr/bin/env python3
"""Selected CSV-only invariant checks and summary printouts for this benchmark folder.

Standard library only. Reads only neighboring results.csv and interrupted_observations.csv.
Evaluates selected CSV assertions (32 primary rows; cached_tokens==0; htod_bytes==13679198208;
expected primary content_sha256 strings on P2A_S/W3-D; 10 blank decode/draft/CPU/hit fields on
W3-D and non-blank on P2A_*; implied_verify_steps == completion_tokens - drafts_accepted;
mtp_acceptance_rate within 1e-5 of drafts_accepted/drafts_offered; 2 Windows + 2 Linux rows per
group; 4 rows in interrupted_observations.csv). Prints group medians and relative % deltas for
selected precomputed CSV columns (prefill_tps_ttrace, non-W3-D decode_tps_ttrace, stage_wait_ms,
route_wait_ms, route_wait_ms_request_done, non-W3-D cpu_ms, elapsed_ms_client), plus selected
interrupted-attempt sensitivity deltas and echoed cancellation notes.

Scope limits: does NOT compute min-max ranges, percentage-point (pp) deltas, or ms/step deltas;
does NOT recompute throughput from tokens/durations; does NOT read or validate README.md or
evidence-manifest.json; does NOT validate a 3+1 interrupted split or the SSH cancellation event;
does NOT authenticate private raw traces/SSEs; and does NOT replay historical inference workloads.
"""
import csv
import pathlib
import statistics
import sys
from decimal import Decimal, ROUND_HALF_UP

HERE = pathlib.Path(__file__).resolve().parent
EXPECTED_HTOD = 13679198208
EXPECTED_PARITY = {
    "P2A_S": "06546f40658a6a057b8b29f7aa0b9a33a85bd086eb5201ef6a92edd6f9507fcc",
    "W3-D": "2fa4dca67e4ac8d478fc9982cfb7f8fb8262c3eb2224172b9cea4d3f94b4f4d2",
}
W3D_BLANK_COLS = [
    "decode_ms_ttrace", "decode_tps_ttrace", "drafts_offered", "drafts_accepted",
    "implied_verify_steps", "decode_ms_per_step", "cpu_ms", "cpu_ms_request_done",
    "expert_hit_rate", "mtp_acceptance_rate",
]
GROUPS = [
    ("P2A_S", "cold"), ("P2A_S", "warm"),
    ("W3-D", "cold"), ("W3-D", "warm"),
    ("P2A_C", "cold"), ("P2A_C", "warm"),
    ("P2A_R", "cold"), ("P2A_R", "warm"),
]


def d_hu(val, places=2):
    q = Decimal("1") if places == 0 else Decimal("1." + "0" * places)
    return str(Decimal(f"{val:.9f}").quantize(q, rounding=ROUND_HALF_UP))


def s_hu(val, places=2):
    t = d_hu(val, places)
    return t if t.startswith("-") else "+" + t


def f_opt(row, col):
    v = row[col].strip()
    return None if v == "" else float(v)


def main():
    with open(HERE / "results.csv", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 32, f"Expected 32 primary rows, got {len(rows)}"

    for i, r in enumerate(rows, 2):
        assert int(r["cached_tokens"]) == 0, f"Row {i}: cached_tokens != 0"
        assert int(r["htod_bytes"]) == EXPECTED_HTOD, f"Row {i}: htod_bytes mismatch"
        if r["workload"] in EXPECTED_PARITY:
            assert r["content_sha256"] == EXPECTED_PARITY[r["workload"]], f"Row {i}: parity hash mismatch"
        if r["workload"] == "W3-D":
            for c in W3D_BLANK_COLS:
                assert r[c] == "", f"Row {i}: W3-D col {c} must be blank (symmetric exclusion)"
        else:
            for c in W3D_BLANK_COLS:
                assert r[c] != "", f"Row {i}: non-W3-D col {c} unexpectedly blank"
            gen = int(r["completion_tokens"])
            doff = int(r["drafts_offered"])
            dacc = int(r["drafts_accepted"])
            steps = int(r["implied_verify_steps"])
            assert steps == gen - dacc, f"Row {i}: implied_verify_steps != gen - dacc"
            assert abs(float(r["mtp_acceptance_rate"]) - (dacc / doff)) < 1e-5

    print("Selected results.csv assertions passed (32 rows; see docstring for check scope).\n")
    print("Aligned segment_sums medians and deltas (rounded half-up after aggregation):")
    print(f"{'Group':10s} | {'Prefill tok/s':18s} {'d%':>7s} | {'Decode tok/s':16s} {'d%':>7s} | {'Stage d%':>8s} | {'Route seg d%':>12s} | {'Route req d%':>12s} | {'CPU seg d%':>10s} | {'E2E d%':>8s}")
    print("-" * 124)

    linux_medians = {}
    for wl, ph in GROUPS:
        wr = [r for r in rows if r["platform"] == "windows_11" and r["workload"] == wl and r["phase"] == ph]
        lr = [r for r in rows if r["platform"] == "linux_cachyos" and r["workload"] == wl and r["phase"] == ph]
        assert len(wr) == 2 and len(lr) == 2

        def med(rs, col):
            return statistics.median([float(x[col]) for x in rs])

        pp_w, pp_l = med(wr, "prefill_tps_ttrace"), med(lr, "prefill_tps_ttrace")
        sw_w, sw_l = med(wr, "stage_wait_ms"), med(lr, "stage_wait_ms")
        rw_w, rw_l = med(wr, "route_wait_ms"), med(lr, "route_wait_ms")
        rwr_w, rwr_l = med(wr, "route_wait_ms_request_done"), med(lr, "route_wait_ms_request_done")
        e2e_w, e2e_l = med(wr, "elapsed_ms_client"), med(lr, "elapsed_ms_client")

        pp_d = 100.0 * (pp_l / pp_w - 1.0)
        sw_d = 100.0 * (sw_l / sw_w - 1.0)
        rw_d = 100.0 * (rw_l / rw_w - 1.0)
        rwr_d = 100.0 * (rwr_l / rwr_w - 1.0)
        e2e_d = 100.0 * (e2e_l / e2e_w - 1.0)

        linux_medians[(wl, ph)] = {"prefill_tps": pp_l, "elapsed_ms": e2e_l}
        if wl == "W3-D":
            print(f"{wl+' '+ph:10s} | {d_hu(pp_w):>7s} -> {d_hu(pp_l):<7s} {s_hu(pp_d):>7s} | {'(prefill only)':16s} {'--':>7s} | {s_hu(sw_d):>8s} | {s_hu(rw_d):>12s} | {s_hu(rwr_d):>12s} | {'--':>10s} | {s_hu(e2e_d):>8s}")
        else:
            dc_w, dc_l = med(wr, "decode_tps_ttrace"), med(lr, "decode_tps_ttrace")
            cpu_w, cpu_l = med(wr, "cpu_ms"), med(lr, "cpu_ms")
            dc_d = 100.0 * (dc_l / dc_w - 1.0)
            cpu_d = 100.0 * (cpu_l / cpu_w - 1.0)
            linux_medians[(wl, ph)]["decode_tps"] = dc_l
            print(f"{wl+' '+ph:10s} | {d_hu(pp_w):>7s} -> {d_hu(pp_l):<7s} {s_hu(pp_d):>7s} | {d_hu(dc_w):>6s} -> {d_hu(dc_l):<6s} {s_hu(dc_d):>7s} | {s_hu(sw_d):>8s} | {s_hu(rw_d):>12s} | {s_hu(rwr_d):>12s} | {s_hu(cpu_d):>10s} | {s_hu(e2e_d):>8s}")

    with open(HERE / "interrupted_observations.csv", encoding="utf-8", newline="") as f:
        irows = list(csv.DictReader(f))
    assert len(irows) == 4, f"Expected 4 interrupted rows (3 completed + 1 cancelled), got {len(irows)}"
    print("\nInterrupted attempt (osb01b_c1_primary_r1) sensitivity vs primary_r2 medians:")
    for r in irows:
        if r["status"] == "cancelled":
            print(f"  {r['workload']} {r['phase']}: CANCELLED ({r['notes']})")
            continue
        ref = linux_medians[(r["workload"], r["phase"])]
        pp = float(r["prefill_tps_ttrace"])
        pp_d = 100.0 * (pp / ref["prefill_tps"] - 1.0)
        dc = f_opt(r, "decode_tps_ttrace")
        e2e = f_opt(r, "elapsed_ms_client")
        dc_s = f"{d_hu(dc)} ({s_hu(100.0*(dc/ref['decode_tps']-1.0))}%)" if dc is not None else "n/a"
        e2e_s = f"{d_hu(e2e,1)} ms ({s_hu(100.0*(e2e/ref['elapsed_ms']-1.0))}%)" if e2e is not None else "missing"
        print(f"  {r['workload']} {r['phase']}: prefill {d_hu(pp)} ({s_hu(pp_d)}%), decode {dc_s}, E2E {e2e_s}")

    print("\nSELECTED CSV ASSERTIONS PASSED (scope limited to verify_recompute.py; README.md and private raw evidence are not read).")


if __name__ == "__main__":
    sys.exit(main())
