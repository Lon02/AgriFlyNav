# AgriFlyNav Episode & Scene Schema

## 1. Episode Record (`sample_episodes_test_unseen.jsonl`)

Each line is a JSON object representing one closed-loop navigation episode:

| Field | Type | Description |
| :--- | :--- | :--- |
| `episode_id` | `string` | Unique episode identifier (e.g., `test_unseen_agri_final_000001`). |
| `scene_id` | `string` | Simulated farm scene identifier (`72` unique scenes across smart farm, realistic farmland, and large-field domains). |
| `split` | `string` | Evaluation split (`train`, `val_seen`, `val_unseen`, `test_unseen`, `unseen_crop`, `unseen_layout`). |
| `task_type` | `string` | One of `crop_inspection`, `anomaly_localization`, `facility_navigation`, `landmark_navigation`, `long_horizon_navigation`. |
| `instruction` | `string` | Natural-language route instruction excluding coordinates, internal IDs, and exact goal poses. |
| `start` | `object` | Initial 3D UAV pose `{x, y, z, yaw_deg, pitch_deg}`. |
| `goal` | `object` | Reference endpoint observation pose `{x, y, z, yaw_deg}` used only on the evaluator side (need not coincide with the target entity's geometric center). |
| `success_radius_m` | `float` | Default horizontal arrival radius (`20.0` m). |
| `max_steps` | `int` | Episode action budget (`reference_action_count + 60`). |
| `shortest_path_m` | `float` | Reference path length in meters (used in SPL). |
| `target_id` | `string` | Evaluator-side instance identifier linking the target to its Cosys-AirSim instance-segmentation mask. |
| `target` | `object` | Structured target description (`id`, `kind`, `semantic_type`, `name_en`, 3D box center/extent, and agronomic attributes such as `crop_type`, `condition`, or `anomaly_kind`). |
| `reference_landmarks` | `list` | Ordered intermediate landmarks traversed along the reference route. |
| `expert_dense_action_count` | `int` | Number of atomic 7-action steps in the collision-free replayed reference trajectory. |
| `expert_macro_action_count` | `int` | Number of uncapped run-length compressed segments in the reference action sequence (the 10-atomic-step cap in Section 3.1 applies only to runtime macro-action policy execution). |

## 2. Anomaly Label to Visual-Proxy Mapping (Section 3.1)

The 11 dataset anomaly labels act as visual appearance proxies across five rendered forms rather than physiological crop modeling:
1. **Canopy discoloration**: `yellowing`, `water_stress`, `drought_stress`, `nitrogen_deficiency`
2. **Reduced density**: `missing_plants`, `missing_seedlings`, `sparse`, `thin_stand`
3. **Lowered lodging patches**: `lodging`
4. **Weed patches**: `weed_patch`
5. **Standing water**: `standing_water`

## 3. Observation & Segmentation Protocol

- **RGB frames**: `640 x 360` PNG (`90°` HFOV), provided to the policy at each decision step.
- **Instance-segmentation frames**: Synchronized `640 x 360` Cosys-AirSim instance-segmentation PNG assigning a unique RGB color to each object/plot/anomaly instance ID. Used strictly on the evaluator side to compute `Visible`, `V&C`, target mask area (`Mask`), `SR∧Vis`, and `SR∧V&C`.
