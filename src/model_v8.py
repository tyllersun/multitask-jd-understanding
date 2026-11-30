"""V8 Unified Model: 4x384 Raw Multi-Window + CrossChunk Fusion + LatentZone + 17-Class Banded Skill Pointer + 81-Role job-role-v4 Head."""
from __future__ import annotations

import torch
import torch.nn.functional as F

from model import SKILL_CATEGORIES, load_taxonomy_vocab
from model_v7 import BandedSpanHeadV7, CrossChunkSalienceRoleHead, XDataUnifiedModelV7
from raw_chunker import MAX_SPAN_WIDTH_V7, MAX_WINDOW_TOKENS_V7, pack_raw_job_windows
from v8_taxonomy_v4 import SKILL_CATEGORIES_V8, SKILL_CAT_V8_TO_IDX


class XDataUnifiedModelV8(XDataUnifiedModelV7):
    """V8 model supporting expanded job-role-v4 (81 L2 / 16 L1) and clean 17-class skill extraction."""

    def __init__(
        self,
        backbone_name: str = 'intfloat/multilingual-e5-small',
        num_l2: int = 81,
        num_l1: int = 16,
        num_oot_protos: int = 24,
        num_skill_cats: int = len(SKILL_CATEGORIES_V8),
    ):
        super().__init__(
            backbone_name=backbone_name,
            num_l2=num_l2,
            num_l1=num_l1,
            num_oot_protos=num_oot_protos,
        )
        hid = self.encoder.config.hidden_size
        self.span_head = BandedSpanHeadV7(hid, num_cats=num_skill_cats, max_width=MAX_SPAN_WIDTH_V7)
        self.role_head = CrossChunkSalienceRoleHead(
            hid, num_l2=num_l2, num_l1=num_l1, num_oot_protos=num_oot_protos,
        )


@torch.no_grad()
def warm_start_v8_from_v7(
    model_v8: XDataUnifiedModelV8,
    v7_sd: dict[str, torch.Tensor],
    v7_vocab: dict,
    v8_vocab: dict,
    v8_tax_data: dict,
    tokenizer,
) -> tuple[int, int]:
    """Warm-start all shared weights + map 63 old L2 / 12 old L1 / 13 old skill cats + semantic-init 18 new L2 roles."""
    cur_sd = model_v8.state_dict()
    loaded = 0
    total = len(cur_sd)

    # 1. Direct copy for every shape-matching tensor (encoder, cross_chunk, zone_head, span proposal/mlp/assert, role fusion/oot)
    for k, v in v7_sd.items():
        if k in cur_sd and cur_sd[k].shape == v.shape:
            cur_sd[k] = v.float().clone()
            loaded += 1

    # 2. Map 13 old skill category prototypes -> 17 new skill category prototypes
    if 'span_head.cat_weight' in v7_sd:
        old_cat_w = v7_sd['span_head.cat_weight'].float()
        old_c2i = {c: i for i, c in enumerate(SKILL_CATEGORIES)}
        new_cat_w = cur_sd['span_head.cat_weight'].float().clone()
        for new_c, new_i in SKILL_CAT_V8_TO_IDX.items():
            if new_c in old_c2i:
                new_cat_w[new_i] = old_cat_w[old_c2i[new_c]]
            elif new_c in ('programming_language', 'natural_language'):
                new_cat_w[new_i] = old_cat_w[old_c2i['language']]
            elif new_c == 'finance_legal':
                new_cat_w[new_i] = 0.7 * old_cat_w[old_c2i['business']] + 0.3 * old_cat_w[old_c2i['other']]
            elif new_c == 'construction_mep':
                new_cat_w[new_i] = 0.6 * old_cat_w[old_c2i['hardware']] + 0.4 * old_cat_w[old_c2i['other']]
            elif new_c == 'healthcare_clinical':
                new_cat_w[new_i] = old_cat_w[old_c2i['other']]
        cur_sd['span_head.cat_weight'] = new_cat_w
        loaded += 1

    # 3. Map 63 old L2 role prototypes & 12 old L1 prototypes by exact label name
    old_l2_map = v7_vocab['l2_to_idx']
    old_l1_map = v7_vocab['l1_to_idx']
    new_l2_labels = v8_vocab['l2_labels']
    new_l1_labels = v8_vocab['l1_labels']

    if 'role_head.w_l2' in v7_sd:
        old_w2 = v7_sd['role_head.w_l2'].float()
        new_w2 = cur_sd['role_head.w_l2'].float().clone()
        for new_i, lbl in enumerate(new_l2_labels):
            if lbl in old_l2_map:
                new_w2[new_i] = old_w2[old_l2_map[lbl]]
        cur_sd['role_head.w_l2'] = new_w2
        loaded += 1

    if 'role_head.w_l1' in v7_sd:
        old_w1 = v7_sd['role_head.w_l1'].float()
        new_w1 = cur_sd['role_head.w_l1'].float().clone()
        for new_i, lbl in enumerate(new_l1_labels):
            if lbl in old_l1_map:
                new_w1[new_i] = old_w1[old_l1_map[lbl]]
        cur_sd['role_head.w_l1'] = new_w1
        loaded += 1

    model_v8.load_state_dict(cur_sd, strict=True)

    # 4. Semantic prototype initialization for the 18 brand-new L2 roles & 4 brand-new L1 families
    model_v8.eval()
    pad_id = int(tokenizer.pad_token_id or 1)
    role_meta: dict[str, dict] = {}
    fam_roles: dict[str, list[str]] = {}
    for fam_id, fspec in v8_tax_data['families'].items():
        fam_roles[fam_id] = list(fspec['roles'].keys())
        for rid, rspec in fspec['roles'].items():
            role_meta[rid] = rspec

    for new_i, rid in enumerate(new_l2_labels):
        if rid in old_l2_map or rid not in role_meta:
            continue
        rm = role_meta[rid]
        title_str = ' / '.join(rm.get('titles', [])[:4])
        body_str = ' '.join(rm.get('cues', []) + rm.get('retrieval_terms', [])) + ' ' + rm.get('decision_description', '')
        pk = pack_raw_job_windows(title_str, body_str, tokenizer, max_windows=1, max_window_tokens=128)
        w = pk['windows'][0]
        wl = w['length']
        ids = torch.tensor([w['ids']], dtype=torch.long).unsqueeze(1)
        attn = torch.ones((1, 1, wl), dtype=torch.long)
        is_t = torch.tensor([w['is_title']], dtype=torch.long).unsqueeze(1)
        cm = torch.ones((1, 1), dtype=torch.long)
        ht = torch.tensor([1.0], dtype=torch.float32)
        _, _, _, z, _ = model_v8.forward_role(ids, attn, is_t, cm, ht)
        model_v8.role_head.w_l2.data[new_i] = F.normalize(z[0].float(), dim=-1)

    for new_i, fam_id in enumerate(new_l1_labels):
        if fam_id in old_l1_map:
            continue
        member_idxs = [v8_vocab['l2_to_idx'][r] for r in fam_roles.get(fam_id, []) if r in v8_vocab['l2_to_idx']]
        if member_idxs:
            mean_v = F.normalize(model_v8.role_head.w_l2.data[member_idxs].mean(dim=0), dim=-1)
            model_v8.role_head.w_l1.data[new_i] = mean_v

    return loaded, total
