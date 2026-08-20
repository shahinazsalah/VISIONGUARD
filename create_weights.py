import torch

from src.models.temporal_transformer import TemporalTransformerClassifier
from src.models.fusion_model import SpatioTemporalFusionModel

# Temporal Transformer
transformer = TemporalTransformerClassifier()
torch.save(transformer.state_dict(), "models/temporal_transformer_model.pt")

# Spatio-Temporal Fusion
fusion = SpatioTemporalFusionModel()
torch.save(fusion.state_dict(), "models/spatiotemporal_fusion_model.pt")

print("✅ Transformer weights created")
print("✅ Fusion weights created")