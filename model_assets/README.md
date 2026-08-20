# Approved offline model assets

The production default is the standard `dinov2_vits14` backbone with an exact
Apache-2.0-approved weight file supplied and reviewed by the deploying client.
The application never downloads weights. Register the file with
`python scripts/register_model_weights.py --weights /secure/dinov2_vits14.pth`.

The repository intentionally contains no patient images, public reference bank,
or unverified weight. `manifest.example.json` documents the required fields.
