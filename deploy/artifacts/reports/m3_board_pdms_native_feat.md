# M3 board PDMS

```json
{
  "protocol": "navsim v1 PDMS, PDMSimulator+PDMScorer(40x0.1s), agent traj 8x0.5s; board engine trajectories, 138 mini scenes",
  "board_pdms": 0.7476879659986096,
  "dev_fakequant_pdms": 0.7471,
  "dev_fp32_pdms": 0.744,
  "delta": 0.000587965998609663,
  "gate": "|board - 0.7471| <= 0.005",
  "verdict": "PASS",
  "per_scene_agreement": {
    "fakequant": {
      "n": 138,
      "mean_abs_delta": 0.018441216305078844,
      "exact_rate": 0.5652173913043478,
      "within_0p05": 0.9782608695652174
    },
    "fp32": {
      "n": 138,
      "mean_abs_delta": 0.006663807668897076,
      "exact_rate": 0.5869565217391305,
      "within_0p05": 0.9782608695652174
    }
  }
}
```
