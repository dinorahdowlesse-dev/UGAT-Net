# UGAT-Net

**U**ser-aware **G**rouped **A**ttention **Net**work for multi-user electricity load forecasting, built upon the iTransformer paradigm.

UGAT-Net treats each user as a token (following iTransformer, which treats each variate as a token). A learned user-aware grouped attention module captures cross-user correlations by injecting soft group membership into self-attention, while preserving individual user characteristics.

## Key idea

- **User-as-token embedding**: each user's historical load series is projected into a token.
- **User-aware grouped attention**: soft user groups are learned from embeddings; group similarity is added as an attention bias.
- **Residual encoder stack**: attention + FFN layers with layer normalization.

## Repository structure

- `model.py` — model definition (`GroupAttention`, `UGATNet`)
- `train_demo.py` — end-to-end training demo on synthetic data
- `requirements.txt` — dependencies

## Quick start

```bash
pip install -r requirements.txt
python train_demo.py
```

To use your own data, replace `generate_synthetic_data()` in `train_demo.py` with a loader that returns `X` of shape `[samples, history_len, num_users]` and `Y` of shape `[samples, pred_len, num_users]`.

## Note

The bundled data is synthetic for demonstration only. Do not upload raw user-level meter data — use public datasets or properly anonymized data.

## License

MIT
