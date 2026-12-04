"""Specialize the static LayerNorm TTIR while retaining its dynamic fallback."""

import re


def specialize(ir, n, reuse):
    fast, fallback = ir.split("    } else {\n")
    limit = re.search(r"%limit = arith.constant (\d+) : i32", fast)
    assert limit and int(limit[1]) == ((n + 2047) // 2048) * 2048
    fast = fast.replace(limit[0], f"%limit = arith.constant {n} : i32").replace(
        "arith.cmpi sle, %N, %limit", "arith.cmpi eq, %N, %limit"
    )
    prefix, body = fast.split("    scf.if %fits {\n")
    body = re.sub(r"%N\b", "%limit", body)
    for k in range((n + 2047) // 2048):
        if 2048 * (k + 1) <= n:
            for mask in (
                f"%_mean_t{k}_a_13",
                f"%_var_t{k}_x_13",
                f"%store_t{k}_mask_12",
            ):
                body, hits = re.subn(rf"(tt.load %\w+), {mask}, %cst :", r"\1 :", body)
                assert hits in (1, 3)
            body, hits = re.subn(
                rf"(tt.store %store_t{k}_3, %store_t{k}_4), %store_t{k}_mask_12 :",
                r"\1 :",
                body,
            )
            assert hits == 1
            body, hits = re.subn(
                rf"^ +%_var_t{k}_x_20 = arith.select [^\n]+\n", "", body, flags=re.M
            )
            assert hits == 1
            body = body.replace(f"%_var_t{k}_x_20", f"%_var_t{k}_x_19")
        if reuse:
            for lhs in (f"%_var_t{k}_x_16", f"%store_t{k}_x_18"):
                body, hits = re.subn(
                    rf"^ +{lhs} = tt.load [^\n]+\n", "", body, flags=re.M
                )
                assert hits == 1
                body = body.replace(lhs, f"%_mean_t{k}_a_16")
    return prefix + "    scf.if %fits {\n" + body + "    } else {\n" + fallback


def rewrite(op, index, shape, stage, ir, variant):
    assert op == "layer_norm" and stage == 0 and variant in ("ln_exact", "ln_reuse")
    return specialize(ir, shape[1], variant == "ln_reuse")
