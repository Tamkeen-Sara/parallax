# Licence register

Every model, tool and dataset Parallax uses has one row here, with its licence and a tag:
`product` (Apache, MIT, BSD or similar, safe for the product build) or `research` (academic
only, non-commercial, GPL or AGPL). The research build, used for the Final Year Project and its
papers, may load any component whose terms allow research use. The product build loads `product`
components only. GPL or AGPL code is never copied into this repository and is used only as a
separate program. Research only datasets are never redistributed. This rule replaces the earlier
Apache or MIT only rule and still needs team and supervisor agreement.

How to read a row. The first column lists the ids that configs and bundle manifests use for the
component; `scripts/check_licences.py` fails when any config or bundle manifest names an id that
is not here. "Checked" is the date someone read the licence on the official model card,
repository or dataset page, or `unverified`. Every row below was first filled from memory on 10
November 2026, so all of them are `unverified` until a team member checks the source and writes
the date. Do not rely on an unverified row for a product decision.

## Shared perception and embeddings

| Ids | Name | Version | Licence | Tag | Used in | Checked |
| --- | --- | --- | --- | --- | --- | --- |
| `rfdetr`, `rf-detr` | RF-DETR (Roboflow) | base and small | Apache 2.0 for the base sizes; check whether larger sizes carry a different licence | product | Person detection | unverified |
| `rtmpose`, `rtmlib` | RTMPose through rtmlib (OpenMMLab) | rtmlib current | Apache 2.0 | product | Pose keypoints | unverified |
| `bytetrack` | ByteTrack | original release | MIT | product | Tracking | unverified |
| `siglip2`, `siglip2-base-16` | SigLIP 2 base/16 (Google) | base/16 | Apache 2.0 | product | Shared embeddings, search baseline | unverified |
| `clip-vit-b16`, `clip-vit-b32`, `openai-clip` | OpenAI CLIP ViT-B/16 and ViT-B/32 weights | original | MIT | product | Module 2 appearance backbone, Module 3 search baseline | unverified |
| `clip-reid` | CLIP-ReID recipe and code (Li et al.) | repository | MIT (verify the code repository) | product | Module 2 appearance training recipe | unverified |
| `vjepa2`, `facebook/vjepa2-vitl-fpc64-256` | V-JEPA 2 ViT-L video encoder (Meta) | fpc64-256 | MIT for code and weights (verify on the model card) | product | Frozen video features for campus normality and the held-out room gap (`scripts/jepa/vjepa_campus.py`) | unverified |
| `ultralytics`, `yolo11-pose`, `yolo11m-pose` | Ultralytics YOLO11 pose | 11 | AGPL 3.0 | research | Keypoints behind the Module 1 fall classifier v2 features; not run by the platform | unverified |

## Module models and training code

| Ids | Name | Version | Licence | Tag | Used in | Checked |
| --- | --- | --- | --- | --- | --- | --- |
| `skeletongait`, `opengait` | SkeletonGait in OpenGait | repository | Academic use only as stated in the plan; verify the repository terms | research | Module 2 gait channel, ablation only | unverified |
| `irra` | IRRA text to person matcher (Jiang and Ye) | repository | Not known; verify the repository | research | Module 3 text to image recipe | unverified |
| `vadclip` | VadCLIP | repository | Not known; verify the repository | research | Module 1 aggression head recipe | unverified |
| `yunet`, `face_detection_yunet` | YuNet face detector (OpenCV Zoo) | 2023mar | MIT | product | C4 face detection, first choice for the Module 2 face channel | unverified |
| `sface`, `face_recognition_sface` | SFace face embedding (OpenCV Zoo) | 2021dec | Apache 2.0 | product | C4 face embedding, first choice for the Module 2 face channel | unverified |
| `insightface`, `scrfd`, `arcface`, `buffalo_l` | InsightFace SCRFD detector and ArcFace embedding packs | buffalo_l | Code MIT; the pretrained packs are for non-commercial research only | research | C4 alternative with stronger published numbers | unverified |
| `adaface` | AdaFace (Kim et al.) | repository | Code MIT; the weights carry the research terms of their training sets (MS1MV2, WebFace4M); verify | research | C4 alternative | unverified |
| `rethinking-par`, `par-baseline` | Pedestrian attribute strong baseline ("Rethinking of Pedestrian Attribute Recognition", Jia et al.) | repository | No licence file in the repository, so its code is not used; C9 reimplements the recipe from the paper | research | C9 recipe source | 2026-12-11 |
| `c7-video-anomaly`, `attribute-vad-reimpl` | Attribute based video anomaly detection (Reiss and Hoshen, TMLR 2025), our reimplementation from the paper | 1 | Apache 2.0 (our code); its parts carry their own rows (Mask R-CNN, keypoint R-CNN, RAFT, CLIP) | research | C7 open row on Avenue, Module 1 Tier 1 candidate; research while the RAFT weights are | 2026-12-11 |
| `attribute-vad`, `accurate-interpretable-vad` | Authors' code and precomputed Avenue representations (github.com/talreiss/Accurate-Interpretable-VAD) | master | Yissum Software Research Licence: research use only, commercial use needs a Yissum licence | research | C7 research row; cloned and run inside the Kaggle kernel only, never copied into this repository | 2026-12-11 |
| `torchvision-maskrcnn`, `torchvision-keypointrcnn` | torchvision Mask R-CNN and keypoint R-CNN ResNet-50 FPN, COCO weights | COCO_V1 | Code BSD 3-Clause; weights trained on COCO | product | C7 open row: objects and pose | unverified |
| `torchvision-raft`, `raft-large` | torchvision RAFT large optical flow, C_T_SKHT_V2 weights | C_T_SKHT_V2 | Code BSD 3-Clause; the weights were trained partly on KITTI, which is non-commercial | research | C7 open row: velocity feature | unverified |
| `c8-fall` | Fall model chosen in C8 | to choose | Record the licence when the model is chosen | research | C8 reproduction on Le2i and Module 1 Tier 2; tagged research until checked | unverified |
| `vllm` | vLLM | current | Apache 2.0 | product | Serves Qwen3 (C10, on Kaggle and the lab workstation) and Qwen3-VL on the lab network | unverified |

## Reasoning, vision and annotation models

| Ids | Name | Version | Licence | Tag | Used in | Checked |
| --- | --- | --- | --- | --- | --- | --- |
| `qwen3:8b`, `qwen3:1.7b`, `qwen3`, `qwen3-8b`, `qwen3-4b`, `Qwen/Qwen3-4B` | Qwen3 family (Alibaba), served locally | 1.7B and 4B (Q4_K_M, CPU) and 8B class, larger if VRAM allows | Apache 2.0 | product | Reasoning agent | unverified |
| `Qwen/Qwen3-VL-2B-Instruct`, `qwen3-vl-2b` | Qwen3-VL-2B | 2B instruct | Apache 2.0 | product | Vision tool, annotation proposals (fallback size) | unverified |
| `qwen3-vl-4b`, `qwen3-vl-8b`, `Qwen/Qwen3-VL-4B-Instruct`, `Qwen/Qwen3-VL-8B-Instruct` | Qwen3-VL-4B and 8B | instruct | Apache 2.0 | product | Annotation proposer (first choice) | unverified |
| `internvl3.5`, `OpenGVLab/InternVL3_5-4B-HF`, `OpenGVLab/InternVL3_5-8B-HF` | InternVL3.5 (transformers format) | 4B and 8B | Apache 2.0 for the sizes the plan names; some sizes inherit their language model's licence | product | Annotation judge (different family from the proposer) | unverified |
| `molmo2` | Molmo2 (Ai2) | to choose | Apache 2.0 as stated in the plan | product | Alternative judge | unverified |
| `smolvlm2` | SmolVLM2 (Hugging Face) | small | Apache 2.0 | product | Cheap first pass judge | unverified |
| `grounded-sam-2` | Grounded SAM 2 (IDEA Research) | repository | Apache 2.0; use local checkpoints only, never the Grounding DINO 1.5 or DINO-X cloud API | product | Annotation stage 1 boxes, masks and tracks | unverified |
| `sam2`, `sam2.1` | SAM 2.1 (Meta) | 2.1 | Apache 2.0 | product | Mask propagation inside Grounded SAM 2 | unverified |
| `grounding-dino` | Grounding DINO (original open release) | original | Apache 2.0 | product | Open vocabulary prompts inside Grounded SAM 2 | unverified |
| `openai/gpt-oss-120b`, `gpt-oss-120b` | gpt-oss-120b on Groq | 120b | Apache 2.0 weights; Groq terms of service apply | research | Public data experiment only, refused on campus sites | unverified |
| `qwen/qwen3.8-27b` | Qwen model name configured as the Groq fallback | as configured | Apache 2.0 if it is a Qwen3 release; confirm the model id exists on Groq | research | Public data experiment only, refused on campus sites | unverified |
| `claude`, `anthropic-api` | Claude through the Anthropic API | any | Proprietary service under the Anthropic terms | research | Optional public data ablation for paper P3 | unverified |

## Annotation and platform tools

| Ids | Name | Version | Licence | Tag | Used in | Checked |
| --- | --- | --- | --- | --- | --- | --- |
| `cvat` | CVAT, self hosted | community edition | MIT | product | Box and track correction | unverified |
| `label-studio` | Label Studio community edition | to trial | Apache 2.0 | product | One day trial only (plan Task 1.10) | unverified |
| `x-anylabeling` | X-AnyLabeling | any | GPL 3.0 | research | Optional standalone helper, never embedded | unverified |
| `postgresql` | PostgreSQL | 16 | PostgreSQL licence | product | Store in production | unverified |
| `pgvector` | pgvector | current | PostgreSQL licence | product | Vector search in the store | unverified |
| `alembic` | Alembic | 1.13 or later | MIT | product | Schema migrations of the store | unverified |
| `psycopg` | psycopg 3 | 3.1 or later | LGPL 3.0 | product | PostgreSQL driver, installed unmodified as a library and never copied into this repository; the team should confirm the product tag | unverified |
| `google-auth` | Google Auth Library for Python | 2.20 or later | Apache 2.0 | product | Signs Firebase Cloud Messaging requests for alert push (P1); optional extra `alerts` | unverified |
| `redis` | Redis | to pin | BSD 3 up to 7.2; RSALv2 or SSPL from 7.4; AGPL 3.0 option from 8.0 | research | Cache and queue; pin 7.2 or use Valkey (BSD 3) for a product build | unverified |
| `mlflow` | MLflow | current | Apache 2.0 | product | Training run tracking | unverified |
| `prometheus` | Prometheus | 2.54.1 | Apache 2.0 | product | Metrics | unverified |
| `grafana` | Grafana OSS | 11.2.0 | AGPL 3.0 | research | Dashboards, run as a separate program for internal use | unverified |
| `nginx` | Nginx | current | BSD 2 | product | Serves the built web app | unverified |
| `fastapi` | FastAPI | current | MIT | product | API | unverified |
| `react`, `vite`, `typescript` | React, Vite and TypeScript | current | MIT, MIT and Apache 2.0 | product | Web app | unverified |
| `pytorch` | PyTorch | current | BSD 3 | product | Training | unverified |
| `onnxruntime` | ONNX Runtime | current | MIT | product | Bundle inference | unverified |
| `opencv` | OpenCV | 4.x | Apache 2.0 | product | Video reading and image processing | unverified |
| `pyav` | PyAV | current | BSD 3 | product | Container header reading for the footage index | unverified |
| `ffmpeg`, `ffprobe` | FFmpeg | build dependent | LGPL 2.1 or later, GPL when built with GPL parts | product | Separate program for probing and cutting; use an LGPL build for a product | unverified |
| `firebase-cloud-messaging` | Firebase Cloud Messaging | service | Google terms of service | product | Text alerts with no faces and no footage | unverified |
| `ibm-plex`, `source-serif-4` | IBM Plex and Source Serif 4 fonts | current | SIL Open Font Licence 1.1 | product | Web app type | unverified |

## Datasets

None of these is stored in git. Research only datasets are never redistributed, and models
trained on them are tagged `research` unless their terms say otherwise.

| Ids | Name | Version | Licence | Tag | Used in | Checked |
| --- | --- | --- | --- | --- | --- | --- |
| `chirla`, `chirla_train` | CHIRLA (Dominguez-Dager et al., Scientific Data 2026, doi 10.1038/s41597-025-06425-3) | `bdager/CHIRLA` on Hugging Face, gated | CC BY 4.0, with an out of scope use clause read from the dataset card (see the note below) | research | Demo site B, Module 2 training split, C3 benchmark | 2026-12-11 |
| `market1501`, `market-1501` | Market-1501 | v15.09.15 | Research use only | research | Module 2 appearance training | unverified |
| `celeb_reid`, `celebreid`, `celeb-reid` | Celeb-reID | official release | Research use only | research | Module 2 clothing change training | unverified |
| `prcc` | PRCC | official release | Research use, agreement required | research | Cloth change and season tests | unverified |
| `ltcc` | LTCC | official release | Research use, request required | research | Cloth change and season tests | unverified |
| `deepchange` | DeepChange | official release | Research use | research | Long term winter to summer change | unverified |
| `cscc` | CSCC | official release | Research use | research | Four season severe clothing change | unverified |
| `iust_personreid` | IUST_PersonReId (Sedighi Moghaddam et al., EAAI 2025) | release | Public per the paper; confirm on the project page | research | Modest and concealing attire evaluation | unverified |
| `pets2006` | PETS2006 | 2006 | Research use | research | Abandoned object evaluation | unverified |
| `aboda` | ABODA | release | Research use | research | Abandoned object evaluation | unverified |
| `avss2007`, `i-lids` | AVSS 2007 i-LIDS abandoned baggage | 2007 | Research and education only | research | Abandoned object evaluation, never product training | unverified |
| `nwpu_campus` | NWPU Campus | release | Academic use | research | Scene dependent campus anomalies | unverified |
| `shanghaitech` | ShanghaiTech Campus | release | Academic use | research | Campus anomalies | unverified |
| `cuhk_avenue`, `avenue` | CUHK Avenue | release | Research use | research | Anomaly detection, attribute model fit | unverified |
| `iitb_corridor` | IITB Corridor | release | Academic use | research | Corridor anomalies | unverified |
| `chad` | Charlotte Anomaly Dataset (CHAD) | release | Not known; verify | research | Campus anomalies | unverified |
| `le2i_fall`, `le2i` | Le2i fall detection | release | Research use | research | Fall classifier training | unverified |
| `ur_fall`, `ur-fall` | UR Fall Detection | release | Research use | research | Fall classifier test | unverified |
| `rwf2000` | RWF-2000 | release | Named from memory; verify availability and terms | research | Aggression training | unverified |
| `xd_violence` | XD-Violence | release | Named from memory; verify availability and terms | research | Aggression training | unverified |
| `ucf_crime` | UCF-Crime | release | Named from memory; verify availability and terms | research | Aggression training | unverified |
| `rstpreid` | RSTPReid | release | Research use | research | Module 3 text to person search | unverified |
| `meva` | MEVA (Kitware), videos, KRTD camera models, site map, coarse 3D site model, activity annotations and actor GPS logs | public release on the MEVA S3 bucket | CC BY 4.0 | product | Phase A site A (D1): a camera subset republished as the private Kaggle dataset `parallax-meva-site-a`, with attribution in its manifest | unverified |
| `mevid` | MEVID person Re-ID annotations on MEVA (Kitware/mevid on GitHub) | release | Verify on the repository; the videos underneath are MEVA (CC BY 4.0) | research | Phase A site A identities, clothing change Re-ID (C2, M1) | unverified |
| `grew` | GREW gait dataset | release | Research use, licence agreement required | research | C5 SkeletonGait reproduction, with GREW and with RTMPose keypoints | unverified |
| `lfw` | Labeled Faces in the Wild | release | No licence stated on the site; research use by convention | research | C4 face verification benchmark | unverified |
| `pa100k`, `pa-100k` | PA-100K pedestrian attributes (Liu et al., HydraPlus-Net) | release, Kaggle mirror `yuulind/pa-100k` | CC BY 4.0, as the authors' HydraPlus-Net README states | product | C9 attribute benchmark and training | 2026-12-11 |
| `rapv2`, `rap` | RAP v2 pedestrian attributes | release | Research use, agreement required | research | C9 alternative benchmark | unverified |
| `peta` | PETA pedestrian attributes | release | Research use | research | C9 alternative benchmark | unverified |

CHIRLA use clause. The dataset card lists as out of scope "any deployment aimed at surveillance,
identification, or monitoring of real people without explicit consent or where it violates privacy
or law", and warns against claims of demographic fairness or broad generalisation, since it holds
22 people in one indoor office. Parallax uses CHIRLA in three ways, all of them research on
recorded data with the consent its authors obtained: training and scoring the Module 2 appearance
model, the C3 benchmark run on the official protocol, and the public demo site B, which replays
the recordings to show the platform and never watches anyone live. None of these is a deployment
on real people. A product built from Parallax must not be trained on CHIRLA or ship it, and no
result on CHIRLA may be presented as evidence of fairness across people or of performance on the
campus. This reading still needs the supervisor's agreement.

## Keeping the register current

Add a row in the same commit that first names a new component in a config, training config or
bundle manifest; `python scripts/check_licences.py` fails otherwise. When you check a source,
replace `unverified` with the date and correct the licence text if it differs.
