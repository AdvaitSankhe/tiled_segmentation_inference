# Tiled CNN Inference with Hann-Window Blending

Tiled inference for CNN segmentation of large geospatial rasters. Each patch's
prediction is weighted by a 2D Hann window so overlapping patches blend smoothly.

The model is a U-Net with optional FPN fusion and two heads: per-pixel embeddings and binary seed-pixel prediction. Originally trained for forest stand instance segmentation from LiDAR and aerial imagery.

