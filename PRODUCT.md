# Product
<!-- impeccable:product-schema 1 -->

## Platform
web

## Stack
Python API on Vercel with a buildless browser interface. The user delegated implementation through the accepted deployment plan.

## Users
Visitors evaluating a graduation project through a working portfolio demo.

## Product Purpose
Run the existing saved models on an uploaded research mammogram and show their actual outputs.

## Capabilities and Constraints
The user explicitly chose to carry over the desktop flow: image upload, side-by-side original scan, segmentation and Grad-CAM, classification summary, visibility controls, rerun, new scan, and PDF export.
CPU-only is the first target; performance and Vercel compatibility require verification.
Preserve the existing model preprocessing, thresholds and voting. Do not invent metrics or silently substitute a segmentation mask for Grad-CAM.
Accept de-identified research images without keeping uploads or results on the server.

## Evidence on Hand
The original PySide6 application, Run831Pipeline implementation and two saved checkpoints in the shared graduation repository.
Source: https://github.com/dilarasnmz/Tumor-Segmentation-Using-Deep-Learning

## Open Decisions
Public release and clinical validation are outside the current implementation. No clinical performance claim has been supplied.
