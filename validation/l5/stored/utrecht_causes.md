# Why the synthetic Utrecht misses, an account after the opening

Written on 2026-12-24 by an independent reviewer's work, after the result (`utrecht_results.json`)
was known. It explains the result and changes nothing in it. Surface values were found by taking
ORSS's own atmosphere off both pictures.

- **The real picture is read rightly:** two other JPEG 2000 decoders give the same values.
- **The air is not the cause:** over black ground ORSS gives 0.081 in B02; the darkest real pixel
  is 0.087.

| Cause, scene mean, simulated minus real | B04 | B08 |
|---|---|---|
| **Total** | **+0.043** | **-0.056** |
| Grass spectra too dry | +0.009 (0.007 to 0.012) | -0.030 (0.027 to 0.032) |
| Paving, roofs and soil too bright | +0.013 (0.010 to 0.017) | +0.005 (0 to 0.013) |
| Greenery missing in town (16 % in the scene, 30 to 40 % in reality) | +0.007 (0.004 to 0.010) | -0.016 (0.010 to 0.023) |
| Woods: sunlit litter between the crowns, crowns too dark in the near infrared | +0.004 | -0.004 |
| Water drawn too bright | +0.001 | -0.004 |
| Light from surroundings that are wrong for the same reasons | +0.008 | -0.005 |
| Not explained | about +0.001 | about -0.002 |

The small remainder proves nothing: the causes were assigned by the simulated land cover, and the
split between paving and missing greenery is the weakest. A fault of ORSS of the size seen in the
desert (0 to 4 % too bright) would hide in these rows. Not looked at: shadows and heights, matt
against directional surfaces, the aerosol's absorption, B5 and B7.
