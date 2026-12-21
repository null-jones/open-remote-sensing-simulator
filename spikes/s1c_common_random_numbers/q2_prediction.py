"""Q2: prediction of an ideal common-sample estimator for the B2 scene (no render): 14 bands (128, 256, 1024 spp) and 64 contiguous bands (256 spp)."""

import crn
import q2_noise as Q
import s1lib

if __name__ == "__main__":
    sp = crn.library()
    case = crn.B.b_cases()["B2"]
    rows = []
    for n_bands, spp in ((14, 128), (14, 256), (14, 1024), (64, 256)):
        r = Q.common_sample_prediction(case, crn.bandset(n_bands), sp, spp)
        r["n_bands"] = n_bands
        rows.append(r)
        print(r)
    s1lib.write_json("q2_prediction_common_sample.json", {"scene": "B2", "sampler": "independent (multinomial)", "rows": rows})
