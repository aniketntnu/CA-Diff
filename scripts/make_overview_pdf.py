#!/usr/bin/env python3
"""Build WHERE_IS_EVERYTHING.pdf (repo root): what exists for the CA-DIFF paper, where it is, how to get it, how to run it.
Sources: README.md sections, CLUSTER_PATHS.md, GitHub release listing (live).
Run:  /cluster/datastore/aniketag/allEnv/detany3d_gpu/bin/python scripts/make_overview_pdf.py  (any python with reportlab)
"""
import json, urllib.request, datetime, re, os
from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.units import cm
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak, Preformatted)

REPO = "aniketntnu/CA-Diff"; TAG = "v1.0"
REL = f"https://github.com/{REPO}/releases/tag/{TAG}"
DL = f"https://github.com/{REPO}/releases/download/{TAG}/"
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

ss = getSampleStyleSheet()
H1 = ParagraphStyle("H1", parent=ss["Heading1"], fontSize=18, spaceAfter=8)
H2 = ParagraphStyle("H2", parent=ss["Heading2"], fontSize=13, spaceBefore=10, spaceAfter=4)
P = ParagraphStyle("P", parent=ss["BodyText"], fontSize=9.5, leading=12.5)
S = ParagraphStyle("S", parent=P, fontSize=8, leading=10)
C = ParagraphStyle("C", parent=ss["Code"], fontSize=7.5, leading=9.5, backColor=colors.whitesmoke)

def esc(s):
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")

def link(url, text=None):
    return f'<a href="{url}" color="blue">{esc(text or url)}</a>'

def tbl(rows, widths, head=True, style=S):
    data = [[Paragraph(c if isinstance(c, str) and c.startswith("<a") else esc(str(c)), style) for c in r] for r in rows]
    t = Table(data, colWidths=widths, repeatRows=1 if head else 0)
    st = [("GRID", (0, 0), (-1, -1), 0.3, colors.grey), ("VALIGN", (0, 0), (-1, -1), "TOP"),
          ("LEFTPADDING", (0, 0), (-1, -1), 3), ("RIGHTPADDING", (0, 0), (-1, -1), 3)]
    if head:
        st += [("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#dde6f0")), ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold")]
    t.setStyle(TableStyle(st)); return t

try:
    assets = json.load(urllib.request.urlopen(f"https://api.github.com/repos/{REPO}/releases/tags/{TAG}"))["assets"]
except Exception:
    assets = []
names = sorted(a["name"] for a in assets)
size = {a["name"]: a["size"] for a in assets}
def fmt(n):
    mb = n / 1e6; return f"{mb/1000:.2f} GB" if mb >= 1000 else f"{mb:.0f} MB"
def grp(prefix):
    return [n for n in names if n.startswith(prefix)]
def asset_rows(prefix, note=""):
    return [[link(DL + n, n), fmt(size[n]), note] for n in grp(prefix)]

story = []
story.append(Paragraph("CA-DIFF (IJDAR 2026) — Where is everything", H1))
story.append(Paragraph(
    "Gurav, Chanda, Krishnan. <i>CA-DIFF: enhancing stylistic consistency in handwriting generation — a diffusion model perspective.</i> "
    f"IJDAR 29, 1445–1465 (2026), {link('https://doi.org/10.1007/s10032-026-00623-4')}.<br/>"
    f"Repository: {link('https://github.com/'+REPO)} &nbsp;&nbsp; Release with all files: {link(REL)} &nbsp;&nbsp; "
    f"Generated {datetime.date.today()}; {len(names)} release files, {sum(size.values())/1e9:.1f} GB.", P))
story.append(Spacer(1, 6))

story.append(Paragraph("1. One-page map", H2))
story.append(tbl([
    ["What", "Where", "How to get / use"],
    ["Code (CA-DIFF, writer classifier, HTR, baselines, metrics)", "GitHub repo, folders ca_diff/, writer_classifier/, htr/, baselines/, metrics/", "git clone https://github.com/aniketntnu/CA-Diff.git"],
    ["CA-DIFF checkpoints (IAM x3 splits + revision, CVL, Norwegian, GNHK, OOV)", "Release assets diffusion_*", "wget <link> (section 3)"],
    ["Writer classifiers / style encoders (MobileNet-V2)", "Release assets writer_classifier_*", "section 4"],
    ["HTR evaluators (CNN-BiLSTM-CTC), all trained variants", "Release assets htr_icdar2025_*", "section 5"],
    ["Baselines we trained (DiffusionPen, SSAD, WordStylist, StylusAI, One-DM CVL)", "Release assets baselines_*", "section 6"],
    ["Training data: 64x256 word crops IAM, CVL, Norwegian, GNHK + GT lists", "Release assets data_*.tar.partNN (+ gt/ in repo)", "cat X.tar.part* | tar -xf -  (section 7)"],
    ["Generated synthetic images used in the paper (CA-DIFF + baselines)", "Release assets synth_*.tar.partNN", "section 8"],
    ["Style-vector / VAE-latent caches (optional speed-up)", "Release assets style_cache_*", "section 9"],
    ["Stable-Diffusion 1.5 VAE", "Release assets supporting_stableDiffusion_vae_*", "put in stableDiffusion/vae/"],
    ["Per-image HWD results, metric logs", "Release asset metrics_hwd_per_image_results_paper1.tar; repo metrics/logs/", ""],
    ["This chat (how the repo was built, all decisions)", "repo docs/chat/*.md and *.redacted.jsonl", "read / feed back to Claude Code"],
    ["Original locations on the authors' cluster", "repo CLUSTER_PATHS.md; bundle /cluster/datastore/aniketag/paper_backup_2026/ca_diff_models/", "scp ... download_parallel.sh (authors)"],
], [5.2*cm, 6.3*cm, 5.5*cm]))

story.append(Paragraph("2. Environment and first run", H2))
story.append(Preformatted(
"conda create -n cadiff python=3.8 -y && conda activate cadiff\n"
"pip install torch==2.3.1 torchvision==0.18.1 --index-url https://download.pytorch.org/whl/cu121\n"
"pip install -r requirements.txt          # diffusers 0.32.2, timm 1.0.15, transformers 4.16.2, opencv 4.1.2\n"
"# data + VAE + a checkpoint\n"
"wget " + DL + "data_IAM_allCrops_preprocess.tar.part00 && cat data_IAM_allCrops_preprocess.tar.part* | tar -xf -\n"
"wget " + DL + "supporting_stableDiffusion_vae_config.json " + DL + "supporting_stableDiffusion_vae_diffusion_pytorch_model.safetensors\n"
"mkdir -p stableDiffusion/vae && mv supporting_stableDiffusion_vae_config.json stableDiffusion/vae/config.json && \\\n"
"  mv supporting_stableDiffusion_vae_diffusion_pytorch_model.safetensors stableDiffusion/vae/diffusion_pytorch_model.safetensors\n"
"wget " + DL + "diffusion_IAM_WordStylistSplit_ema_ckpt.pt\n"
"# edit ca_diff/config.py: iam_path=<allCrops_preprocess>, gt_train=./gt/gan.iam.tr_va.gt.filter27,\n"
"#   authorBasePath=<folder holding models/ema_ckpt.pt>, globalStylePath=<style_cache pkl or recompute>\n"
"cd ca_diff && python trainMoreHeads.py --stable_dif_path ../stableDiffusion   # train\n"
"python inference.py --stable_dif_path ../stableDiffusion                       # generate synthetic set\n"
"cd ../htr && python train_htr_icdar2025.py && python test_htrICDAR2025.py      # HTR CER/WER", C))
story.append(Paragraph("Full per-dataset commands, flags and the table-to-file map are in README.md sections 4–10.", P))

def section(title, prefix, widths=(9.5*cm, 2*cm, 5.5*cm), note_fn=None):
    story.append(Paragraph(title, H2))
    rows = [["Release file (click to download)", "Size", "Use"]]
    for n in grp(prefix):
        rows.append([link(DL + n, n), fmt(size[n]), note_fn(n) if note_fn else ""])
    if len(rows) == 1:
        rows.append(["(none uploaded yet — see ASSETS.md for the live list)", "", ""])
    story.append(tbl(rows, list(widths)))

def diff_note(n):
    if "WordStylistSplit" in n: return "IAM, WordStylist split: Tables 1, 3, 6; generate with ca_diff/inference.py"
    if "DiffusionPenSplit" in n: return "IAM, DiffusionPen official split: Tables 2, 4, 6; inferenceStlyDiff_DiffPen.py"
    if "OneDMSplit" in n: return "IAM, One-DM official split: Tables 2, 4, 6; inferenceStlyDiff_OneDm.py"
    if "rebuttal" in n: return "revision re-trains (DiffPen/One-DM splits, *OnlyMidStyle = mid-SE-only ablation)"
    if "CVL_rebuttal" in n: return "CVL revision re-train"
    if "_CVL_" in n: return "CVL: Tables 1, 3, 6; inferenceCVL.py"
    if "Norwegian" in n: return "NorHand: Tables 1, 3; inferenceNorwegian.py"
    if "GNHK" in n: return "GNHK: Tables 1, 3, 6; inferenceStlyDiff_GNHK.py"
    if "OOV" in n: return "OOV model, Fig. 8"
    return ""
section("3. CA-DIFF diffusion checkpoints (use the ema_* file for generation)", "diffusion_", note_fn=diff_note)

def wc_note(n):
    if "mobilenet_v2-b" in n: return "ImageNet init for all writer classifiers"
    if "_IAM_" in n: return "IAM style extractor used by CA-DIFF train/inference"
    if "_CVL_" in n: return "CVL writer classifier / style encoder (writer_classifier/mobileNetCVL_2.py)"
    if "Norwegian" in n: return "Norwegian (mobileNetTrainNor.py)"
    if "GNHK" in n: return "GNHK (gnhkStyleDiff.py)"
    return ""
section("4. Writer classifiers = style encoders and writer-ID judges (Tables 3, 4, 9, 10)", "writer_classifier_", note_fn=wc_note)

def htr_note(n):
    if "trained_IAM" in n: return "IAM real + CA-DIFF synthetic (WordStylist split)"
    if "ckpt_diffPenGt" in n: return "IAM, DiffusionPen split"
    if "oneDmSyntheticIAM_ssad" in n: return "IAM, One-DM split, SSAD synthetic"
    if "oneDmSyntheticIAM" in n: return "IAM, One-DM split"
    if "cvl_rebutal" in n: return "CVL with DiffPen / SSAD synthetic"
    if "_cvl_" in n: return "CVL (bestWER_0.2035 = real-only evaluator)"
    if "norwegian" in n: return "Norwegian (OnlyOriginalData = real only)"
    if "gnhk" in n: return "GNHK"
    if "_k_" in n: return "Table 5 k-ablation"
    if "variability" in n: return "variability runs"
    return ""
section("5. HTR checkpoints (htr/models.py, load with test_htrICDAR2025.py)", "htr_", note_fn=htr_note)

def base_note(n):
    if "DiffusionPen_CVL" in n: return "DiffusionPen trained by us on CVL (+ style MobileNets)"
    if "DiffusionPen_GNHK" in n: return "DiffusionPen trained by us on GNHK"
    if "SSAD_IAM" in n: return "SSAD (TS) on IAM"
    if "SSAD_CVL" in n: return "SSAD (TS) on CVL"
    if "SSAD_GNHK" in n: return "SSAD (TS) on GNHK"
    if "OneDM_CVL" in n: return "One-DM from scratch on CVL, 1000 ep (baselines/onedm_cvl/)"
    if "WordStylist_CVL" in n: return "WordStylist trained on CVL"
    if "WordStylist_Norwegian" in n: return "WordStylist trained on Norwegian"
    if "WordStylist_GNHK" in n: return "WordStylist trained on GNHK"
    if "StylusAI" in n: return "StylusAI-style model on IAM (Table 3 row)"
    return ""
section("6. Baselines trained by us (code in baselines/)", "baselines_", note_fn=base_note)

story.append(Paragraph("7. Training data (64x256 pre-processed word crops)", H2))
story.append(Paragraph("Third-party datasets (IAM, CVL, GNHK, NorHand): provided for reproducibility; obtain the originals and respect their licences. "
                       "Extract with <font face='Courier'>cat NAME.tar.part* | tar -xf -</font>. GT lists (image-id,writer transcription) are in ca_diff/gt/.", P))
rows = [["Release file", "Size", "Folder after extraction / GT list"]]
gtmap = {"IAM": "allCrops_preprocess/ ; gt/gan.iam.tr_va.gt.filter27 (WordStylist split), gt/diffPen.txt, gt/IAM64_train.txt (One-DM)",
         "CVL": "allCrops_preprocess/ ; gt/cvlTrain.txt, gt/cvlTest_sorted.txt",
         "Norwegian": "allCrops_preprocess_norwegian/ ; norwegian9000_train_0_All.filter27",
         "GNHK": "allCrops_preprocess/ ; gt/gnhk_1.txt, gt/gnhk_1_ocr*.txt"}
for n in grp("data_"):
    k = n.split("_")[1]
    rows.append([link(DL + n, n), fmt(size[n]), gtmap.get(k, "")])
story.append(tbl(rows, [7.5*cm, 2*cm, 7.5*cm]))

story.append(Paragraph("8. Generated (synthetic) images used for the HTR / writer-ID / FID experiments", H2))
def syn_note(n):
    m = re.match(r"synth_(.*)\.tar\.part(\d+)", n)
    return {"CADIFF_IAM_WordStylistSplit": "CA-DIFF IAM (WordStylist split); 600-step set included",
            "CADIFF_IAM_DiffusionPenSplit": "CA-DIFF IAM (DiffusionPen split)",
            "CADIFF_IAM_OneDMSplit": "CA-DIFF IAM (One-DM split)",
            "CADIFF_IAM_ablation_midSEdrop": "ablation: mid SE dropped",
            "CADIFF_IAM_k_ablation_Table5": "Table 5: k = 1..4 style samples",
            "CADIFF_CVL": "CA-DIFF CVL (+ mid-layer-deactivated variant)",
            "CADIFF_Norwegian": "CA-DIFF Norwegian (+ WordStylist Norwegian baseline batch)",
            "CADIFF_GNHK_and_DiffPen_GNHK": "CA-DIFF GNHK and DiffusionPen GNHK",
            "baseline_SSAD_IAM_CVL_GNHK": "SSAD baseline images, IAM/CVL/GNHK",
            "baseline_DiffusionPen_IAM_CVL_GNHK": "DiffusionPen baseline images, IAM/CVL/GNHK",
            "baseline_WordStylist_IAM_authorModel": "WordStylist official IAM model images",
            "baseline_WordStylist_CVL": "WordStylist CVL images"}.get(m.group(1) if m else "", "")
rows = [["Release file", "Size", "Content"]]
for n in grp("synth_"):
    rows.append([link(DL + n, n), fmt(size[n]), syn_note(n)])
story.append(tbl(rows, [8*cm, 2*cm, 7*cm]))

section("9. Caches and supporting weights", "style_cache_", note_fn=lambda n: "globalStylePath / vaeFromDict input; IAM VAE cache is split in parts (cat parts > .pkl)")
section("", "supporting_", note_fn=lambda n: "Stable-Diffusion 1.5 VAE; place in stableDiffusion/vae/")
section("", "metrics_", note_fn=lambda n: "per-image HWD / distance CSVs behind Table 6")

story.append(Paragraph("10. Not available (must be re-trained)", H2))
story.append(Paragraph("Input-SE-removed and output-SE-removed checkpoints of Tables 7–12 (re-train with ca_diff/unet3.py, unet4.py, unet5.py variants); "
                       "Norwegian DiffusionPen / SSAD baseline checkpoints and images. One-DM IAM and DiffusionPen IAM official weights come from their authors' repositories.", P))

story.append(Paragraph("11. Recovering the work with Claude Code", H2))
story.append(Paragraph("docs/chat/ holds the complete, secret-redacted transcript of the session that located the code, built the bundle, "
                       "pushed the repository and uploaded every asset (Markdown summary + raw .jsonl). Giving it to Claude Code together with this PDF, "
                       "README.md and CLUSTER_PATHS.md is enough to find every original file on the cluster and to repeat or extend the uploads. "
                       "scripts/list_release_assets.py regenerates ASSETS.md; scripts/export_chat.py exported the chat; scripts/make_overview_pdf.py built this PDF.", P))

doc = SimpleDocTemplate(os.path.join(ROOT, "WHERE_IS_EVERYTHING.pdf"), pagesize=A4, leftMargin=1.5*cm, rightMargin=1.5*cm, topMargin=1.5*cm, bottomMargin=1.5*cm,
                        title="CA-DIFF — where is everything", author="Aniket Gurav")
doc.build(story)
print("wrote WHERE_IS_EVERYTHING.pdf with", len(names), "assets")
