"""One direct-planning VLM prefill -> planner KV and uncompressed encoder BEV.

Unlike QwenDrivePerception.infer, select current images in VIEW-major order.
The caller must supply calibration resized to the actual planning image grids.
"""
import torch


def current_image_indices(num_views, num_frames):
    return [(view+1)*num_frames-1 for view in range(num_views)]


def configure_camera_frustum(view_transform, height, width, device):
    """Same released UVTR camera sampling at the actual processor resolution.

    Only plain runtime geometry attributes change; no weights, BEV grid or
    learned features are resized. Explicit device avoids the released property's
    default-CUDA-device assumption when the frozen head lives on GPU 1.
    """
    view_transform.frustum_range = list(view_transform.frustum_range)
    view_transform.frustum_range[3:5] = [width, height]
    bounds, steps = view_transform.frustum_range, view_transform.frustum_size
    view_transform._frustum = torch.stack(torch.meshgrid(
        *[torch.arange(bounds[i],bounds[i+3],steps[i],device=device) for i in range(3)],
        indexing='ij'),dim=-1)


@torch.no_grad()
def extract_frozen(model, perception, inputs, img_metas, num_views=3, num_frames=4):
    model.eval()
    perception.eval()
    if any(p.requires_grad for p in model.parameters()) or any(p.requires_grad for p in perception.parameters()):
        raise ValueError('freeze both models before feature extraction')
    grids = inputs['image_grid_thw']
    if len(grids) != num_views*num_frames or inputs['input_ids'].shape[0] != 1:
        raise ValueError('feature extractor supports one complete view-major scene at a time')
    indices = current_image_indices(num_views, num_frames)
    if not torch.all(grids[:,0] == 1):
        raise ValueError('expected independently packed images (temporal grid=1)')
    if not torch.all(grids[indices,1:] == grids[indices[0],1:]):
        raise ValueError('current cameras have unequal grids; do not silently reshape/pad them')
    if len(img_metas['cam_order']) != num_views:
        raise ValueError('calibration camera count mismatch')
    captured = {}
    visual = model.vlm.model.visual
    def tap(module, args):
        captured['patches'] = args[0]
    handle = visual.merger.register_forward_pre_hook(tap)
    try:
        outputs = model.vlm(input_ids=inputs['input_ids'], pixel_values=inputs['pixel_values'],
                            image_grid_thw=grids, mm_token_type_ids=model._modality_ids(inputs['input_ids']),
                            use_cache=True, output_hidden_states=True)
    finally:
        handle.remove()
    # Preserve released perception tap semantics, including its explicit final norm.
    hidden = model.vlm.model.language_model.norm(outputs.hidden_states[-1])
    patches = visual.merger.norm(captured['patches'])
    vit = perception._premerge_grids(patches, grids)
    image_tokens = hidden[0][inputs['input_ids'][0] == model.config.vlm_config.image_token_id]
    counts = (grids[:,1]*grids[:,2]//4).tolist()
    if sum(counts) != image_tokens.shape[0]:
        raise ValueError('image placeholder/token-grid count mismatch')
    per_image = image_tokens.split(counts)
    h, w = map(int, grids[indices[0],1:].tolist())
    expected_hw = (h*model.config.image_patch_size, w*model.config.image_patch_size)
    if any(tuple(shape[:2]) != expected_hw for shape in img_metas['img_shape']):
        raise ValueError('calibration resize does not match current planning image resolution')
    configure_camera_frustum(perception.bev_modeling.view_trans, *expected_hw, inputs['input_ids'].device)
    dtype = next(perception.bev_modeling.parameters()).dtype
    # The released frozen BEV CUDA kernels require homogeneous BF16 storage.
    # Autocast promotes LayerNorm output to FP32 and otherwise breaks scatter_add.
    # Explicit BF16 weights/inputs reproduce its original inference precision.
    with torch.autocast(inputs['input_ids'].device.type, enabled=False):
        outs = perception.bev_modeling(
            img_vit_feats=torch.stack([vit[i] for i in indices]).to(dtype),
            img_llm_feats=torch.stack([per_image[i].reshape(h//2,w//2,-1) for i in indices]).to(dtype),
            img_metas=[img_metas], latent_only=True)
    latent = outs['bev_embed']
    c = perception.config
    if latent.shape != (1,c.bev_h*c.bev_w,c.embed_dim):
        raise ValueError(f'unexpected raw encoder shape {latent.shape}')
    anchor = model._rope_positions(inputs['input_ids'], grids)[:,:,-1]
    return dict(scene_cache=model._scene_cache(outputs.past_key_values),
                position_anchor=anchor, bev_latent=latent.detach(),
                current_image_indices=indices)
