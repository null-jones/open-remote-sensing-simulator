"""Q2: prediction of an ideal common-sample estimator for the B2 scene (no render), for 256 and 1024 spp."""

import crn
import q2_noise as Q
import s1lib

if __name__ == "__main__":
    bs, sp = crn.bandset(), crn.library()
    case = crn.B.b_cases()["B2"]
    rows = [Q.common_sample_prediction(case, bs, sp, spp) for spp in (128, 256, 1024)]
    for r in rows:
        print(r)
    s1lib.write_json("q2_prediction_common_sample.json", {"scene": "B2", "bands": 14, "rows": rows})
