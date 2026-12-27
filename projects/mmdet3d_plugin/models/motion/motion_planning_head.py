from typing import List, Optional, Tuple, Union
import warnings
import copy

import numpy as np
import cv2
import torch
import torch.nn as nn

from mmcv.utils import build_from_cfg
from mmcv.cnn import Linear, bias_init_with_prob
from mmcv.runner import BaseModule, force_fp32
from mmcv.cnn.bricks.registry import (
    ATTENTION,
    PLUGIN_LAYERS,
    POSITIONAL_ENCODING,
    FEEDFORWARD_NETWORK,
    NORM_LAYERS,
)
from mmdet.core import reduce_mean
from mmdet.models import HEADS
from mmdet.core.bbox.builder import BBOX_SAMPLERS, BBOX_CODERS
from mmdet.models import build_loss

from projects.mmdet3d_plugin.datasets.utils import box3d_to_corners
from projects.mmdet3d_plugin.core.box3d import *
from projects.mmdet3d_plugin.models.diffusion import DistributionModule, PredictModel

from ..attention import gen_sineembed_for_position
from ..blocks import linear_relu_ln
from ..instance_bank import topk
from ..language import build_language_module
from ..language.packet import split_packet
from .safety_check import check_rollback_cfg
from .meta_action import FEEDBACK_ACTION_SOURCES, MIX_STAT_KEYS, FeedbackMixSampler, gt_meta_action


@HEADS.register_module()
class MotionPlanningHead(BaseModule):
    def __init__(
        self,
        fut_ts=12,
        fut_mode=6,
        ego_fut_ts=6,
        ego_fut_mode=3,
        motion_anchor=None,
        plan_anchor=None,
        embed_dims=256,
        pred_delta=False,
        select_command_kd=False,
        adapter_tag=False,
        decouple_attn=False,
        instance_queue=None,
        operation_order=None,
        temp_graph_model=None,
        graph_model=None,
        cross_graph_model=None,
        norm_layer=None,
        ffn=None,
        refine_layer=None,
        motion_sampler=None,
        motion_loss_cls=None,
        motion_loss_reg=None,
        planning_sampler=None,
        distribution_cfg=None,
        dqn_cfg=None,
        multi_modal_cfg=None,
        plan_loss_cls=None,
        plan_loss_reg=None,
        plan_loss_status=None,
        loss_vae_gen=None,
        kd_loss_cls=None,
        kd_loss_reg=None,
        kd_loss_feats=None,
        kd_loss_en_feats=None,
        kd_loss_de_feats=None,
        motion_decoder=None,
        planning_decoder=None,
        language_module=None,
        num_det=50,
        num_map=10,
        lang_packet_cfg=None,
        lang_packet_refine_idx=-1,
        lang_packet_dump=False,
        ego_status_input=None,
    ):

        super(MotionPlanningHead, self).__init__()
        self.fut_ts = fut_ts
        self.fut_mode = fut_mode
        self.ego_fut_ts = ego_fut_ts
        self.ego_fut_mode = ego_fut_mode
        self.pred_delta = pred_delta
        self.select_command_kd = select_command_kd
        self.adapter_tag = adapter_tag

        self.decouple_attn = decouple_attn
        self.operation_order = operation_order

        # =========== build modules ===========
        def build(cfg, registry):
            if cfg is None:
                return None
            return build_from_cfg(cfg, registry)
        
        self.instance_queue = build(instance_queue, PLUGIN_LAYERS)
        self.motion_sampler = build(motion_sampler, BBOX_SAMPLERS)
        self.planning_sampler = build(planning_sampler, BBOX_SAMPLERS)
        self.motion_decoder = build(motion_decoder, BBOX_CODERS)
        self.planning_decoder = build(planning_decoder, BBOX_CODERS)
        self.op_config_map = {
            "temp_gnn": [temp_graph_model, ATTENTION],
            "gnn": [graph_model, ATTENTION],
            "cross_gnn": [cross_graph_model, ATTENTION],
            "norm": [norm_layer, NORM_LAYERS],
            "ffn": [ffn, FEEDFORWARD_NETWORK],
            "refine": [refine_layer, PLUGIN_LAYERS],
        }
        self.layers = nn.ModuleList(
            [
                build(*self.op_config_map.get(op, [None, None]))
                for op in self.operation_order
            ]
        )
        self.embed_dims = embed_dims

        # =========== language feedback (A 통합) ===========
        # 철칙: enabled=False(기본)면 출력은 원본과 100% 동일(회귀).
        lang_cfg = language_module or {}
        self.use_feedback = lang_cfg.get("enabled", False)
        self.split = lang_cfg.get("split", None)
        self.trigger_threshold = lang_cfg.get("trigger_threshold", 0.5)
        # 롤백(B, safety_check.py): 켜면 1차 결과도 decoder로 넘겨서 1차+2차 후보를 같이 충돌 검사
        self.counterfactual_check = lang_cfg.get("counterfactual_check", False)
        self.rollback_mode = lang_cfg.get("rollback_mode", "pool")  # "pool" / "collision"
        # 되먹임에 넣을 행동의 출처 (상한 실험용):
        #   "lm"   = 언어 모델이 낸 행동 (기본, 원래 경로)
        #   "rule" = 1차 궤적에서 규칙으로 뽑은 행동 (패킷의 meta_action, E 규칙). LM을 만들지 않음
        #   "gt"   = GT 미래 궤적의 행동 (같은 규칙·문턱). 미래 정보라 실험 전용. 미래가 잘린 샘플은 1차 유지
        self.action_source = lang_cfg.get("action_source", "lm")
        assert self.action_source in FEEDBACK_ACTION_SOURCES, (
            f"language_module.action_source={self.action_source!r}, expected one of {FEEDBACK_ACTION_SOURCES}"
        )
        # "mix"  = 학습 중 샘플마다 gt / rule / 틀리게 섞은 gt / 끔 중 하나 (meta_action.py MIX_*). 평가(eval)에서는 rule
        self._mix_sampler = None
        self._mix_stats = None
        if self.action_source == "mix":
            seed = lang_cfg.get("mix_seed", torch.initial_seed())  # train.py set_random_seed(--seed)가 build 전에 불림
            if torch.distributed.is_available() and torch.distributed.is_initialized():
                seed += torch.distributed.get_rank()
            self._mix_sampler = FeedbackMixSampler(int(seed))
        check_rollback_cfg(lang_cfg)  # 롤백(B): 설정 값 오타·조합 실수를 만들 때 바로 확인 (학습 전에 멈춤)
        # 켜져 있을 때만 만든다 (off면 언어 모델(1.8B)도 안 불러옴)
        self.adaln = None
        self.language_model = None
        if self.use_feedback:
            self.adaln = build(lang_cfg.get("adaln", None), PLUGIN_LAYERS)  # B: forward(meta_idx)->(g,b,a)
            assert self.adaln is not None, "language_module.enabled=True 인데 adaln 설정이 없습니다"
            # C: infer_batch([scene_input])->[(meta_idx, sentence)], C의 factory로 생성 (type: mock / hf / LanguageModule)
            # rule / gt 는 언어 모델을 쓰지 않으므로 만들지 않는다 (1.8B를 불러오지 않음)
            if self.action_source == "lm":
                self.language_model = build_language_module(lang_cfg.get("language_model", None))
                assert self.language_model is not None, (
                    "language_module.enabled=True, action_source='lm' 인데 language_model 설정이 없습니다"
                )
        # C: 언어모듈 입력(scene_input)을 만드는 패킷 빌더. 되먹임을 켜면 필수, 트리거가 걸린 때만 계산.
        # lang_packet_dump: forward 끝 패킷을 planning_output에 저장 (덤프용, attach_packet_dumper가 켬)
        # lang_packet_refine_idx: 그 덤프 패킷에 쓸 refine 출력 (-1 = 마지막)
        self.lang_packet_builder = build(lang_packet_cfg, PLUGIN_LAYERS)
        self.lang_packet_refine_idx = lang_packet_refine_idx
        self.lang_packet_dump = lang_packet_dump
        if self.use_feedback:
            assert self.lang_packet_builder is not None, "language feedback needs lang_packet_cfg (scene_input comes from the packet)"

        if self.decouple_attn:
            self.fc_before = nn.Linear(
                self.embed_dims, self.embed_dims * 2, bias=False
            )
            self.fc_after = nn.Linear(
                self.embed_dims * 2, self.embed_dims, bias=False
            )
        else:
            self.fc_before = nn.Identity()
            self.fc_after = nn.Identity()

        self.motion_loss_cls = build_loss(motion_loss_cls)
        self.motion_loss_reg = build_loss(motion_loss_reg)
        self.plan_loss_cls = build_loss(plan_loss_cls)
        self.plan_loss_reg = build_loss(plan_loss_reg)
        self.plan_loss_status = build_loss(plan_loss_status)

        # distribution model
        if distribution_cfg is not None:
            self.with_cur = distribution_cfg.with_cur
            self.latent_dim = distribution_cfg.latent_dim
            self.layer_dim = distribution_cfg.layer_dim
            self.future_concate = distribution_cfg.future_concate # while concate present feature
            self.log_paramter = distribution_cfg.log_paramter
            self.temporal_frames = distribution_cfg.temporal_frames
            self.auto_regression = distribution_cfg.get('auto_regression', False)
            if self.auto_regression is True:
                assert self.temporal_frames == 6, "Auto regression must have time dimension as 6"
                assert self.fut_ts == self.ego_fut_ts, "Agent future steps must same as Ego"
            self.present_distribution = DistributionModule(
                distribution_cfg.present_distribution_in_channels,
                distribution_cfg.latent_dim,
                min_log_sigma=distribution_cfg.min_log_sigma,
                max_log_sigma=distribution_cfg.max_log_sigma,
            )

            self.future_distribution = DistributionModule(
                distribution_cfg.future_distribution_in_channels,
                distribution_cfg.latent_dim,
                min_log_sigma=distribution_cfg.min_log_sigma, 
                max_log_sigma=distribution_cfg.max_log_sigma,
            )

            self.predict_model = PredictModel(
                in_channels=distribution_cfg.latent_dim,
                out_channels=self.embed_dims,
                hidden_channels=distribution_cfg.latent_dim * 2,
                num_layers=distribution_cfg.layer_dim,
                temporal_frames=distribution_cfg.temporal_frames,
            )
            self.vae_model = True

        else:
            self.vae_model = None
        self.loss_vae_gen = build_loss(loss_vae_gen)

        # Reinforcement learning model
        if dqn_cfg is not None:
            self.dqn_model = build(dqn_cfg, PLUGIN_LAYERS)
        else:
            self.dqn_model = None

        # Knowledge distillation setting
        if kd_loss_cls is not None:
            self.kd_loss_cls = build_loss(kd_loss_cls)
        else:
            self.kd_loss_cls = None
        if kd_loss_reg is not None:
            self.kd_loss_reg = build_loss(kd_loss_reg)
        else:
            self.kd_loss_reg = None
        if kd_loss_feats is not None:
            self.kd_loss_feats = build_loss(kd_loss_feats)   
        else:
            self.kd_loss_feats = None  
        if kd_loss_en_feats is not None:
            self.kd_loss_en_feats = build_loss(kd_loss_en_feats)   
        else:
            self.kd_loss_en_feats = None  
        if kd_loss_de_feats is not None:
            self.kd_loss_de_feats = build_loss(kd_loss_de_feats)   
        else:
            self.kd_loss_de_feats = None 
   
        # Adpater for knowdledge distillation
        if self.adapter_tag:
            self.feature_adapter = nn.Sequential(
                nn.Linear(self.embed_dims, self.embed_dims),
                nn.ReLU(),
                nn.Linear(self.embed_dims, self.embed_dims),
            )

        # multi modal setting
        if multi_modal_cfg is not None:
            self.multi_modal = True
            self.plan_instance_dim = multi_modal_cfg.plan_instance_dim
            self.ego_feature_avp = nn.AdaptiveAvgPool1d(1)
            self.ego_pos_avp = nn.AdaptiveAvgPool1d(1)
        else:
            self.multi_modal = False
            self.plan_instance_dim = 128

        # motion init anchor and encoder
        motion_anchor = np.load(motion_anchor)
        self.motion_anchor = nn.Parameter(
            torch.tensor(motion_anchor, dtype=torch.float32),
            requires_grad=False,
        )
        self.motion_anchor_encoder = nn.Sequential(
            *linear_relu_ln(embed_dims, 1, 1),
            Linear(embed_dims, embed_dims),
        )

        # plan init anchor and encoder
        plan_anchor = np.load(plan_anchor)
        self.plan_anchor = nn.Parameter(
            torch.tensor(plan_anchor, dtype=torch.float32),
            requires_grad=False,
        )
        self.plan_anchor_encoder = nn.Sequential(
            *linear_relu_ln(embed_dims, 1, 1),
            Linear(embed_dims, embed_dims),
        )

        # planning instance and anchor delta
        plan_anchor_delta = np.copy(plan_anchor)
        plan_anchor_delta[:, :, 1:, :] = plan_anchor_delta[:, :, 1:, :] - plan_anchor_delta[:, :, :-1, :]
        self.plan_anchor_delta = nn.Parameter(
            torch.tensor(plan_anchor_delta, dtype=torch.float32),
            requires_grad=False,
        )
        self.plan_instance_encoder = nn.Sequential(
            *linear_relu_ln(self.plan_instance_dim * self.ego_fut_ts, 1, 1),
            Linear(self.plan_instance_dim * self.ego_fut_ts, embed_dims),
        )

        self.num_det = num_det
        self.num_map = num_map

        # 측정 ego status(CAN) 입력 (2026-12-27, D+ego 기준선 exp/d-ego-status-3090 3bc9ce0과 같은 코드). None = 원래 구조.
        # dict(speed_idx=6, accel_idx=0): ego_status[speed_idx] (CAN pose vel x, m/s),
        # ego_status[accel_idx] (CAN pose accel x, m/s^2), CAN 유무 플래그 3개 값을 MLP로 임베딩해서
        # 디코더에 들어가는 ego 쿼리(3*ME개 전부)에 더한다. 마지막 층 0 초기화 -> 학습 시작 시 원래 출력과 같음.
        self.ego_status_input = ego_status_input
        if ego_status_input is not None:
            self.ego_status_encoder = nn.Sequential(
                nn.Linear(3, embed_dims), nn.ReLU(inplace=True), nn.Linear(embed_dims, embed_dims))

    def _ego_status_vec(self, metas, ref):
        """[B, 3] = (speed, accel, has_can). CAN 없는 프레임(ego_status 10칸 전부 0, nuscenes_converter가
        CAN 메시지를 못 찾으면 0으로 채움)은 accel=0, has_can=0. 가속도 LM의 'accel unknown'과 같은 기준이고
        speed는 LM처럼 ego_status 값 그대로(이때 0). 학습·평가·주행 모두 이 함수 하나로 처리."""
        es = metas["ego_status"]
        if not torch.is_tensor(es):
            es = torch.stack([torch.as_tensor(e) for e in es])
        es = es.to(device=ref.device, dtype=torch.float32).reshape(ref.shape[0], -1)
        cfg = self.ego_status_input
        has_can = (es.abs().sum(-1) > 0).float()
        speed = es[:, cfg["speed_idx"]]
        accel = es[:, cfg["accel_idx"]] * has_can
        return torch.stack([speed, accel, has_can], dim=-1)

    def init_weights(self):
        for i, op in enumerate(self.operation_order):
            if self.layers[i] is None:
                continue
            elif op != "refine":
                for p in self.layers[i].parameters():
                    if p.dim() > 1:
                        nn.init.xavier_uniform_(p)
        for m in self.modules():
            if hasattr(m, "init_weight"):
                m.init_weight()
        if self.ego_status_input is not None:
            nn.init.zeros_(self.ego_status_encoder[-1].weight)
            nn.init.zeros_(self.ego_status_encoder[-1].bias)

    def get_motion_anchor(
        self, 
        classification, 
        prediction,
    ):
        cls_ids = classification.argmax(dim=-1)
        motion_anchor = self.motion_anchor[cls_ids]
        prediction = prediction.detach()
        return self._agent2lidar(motion_anchor, prediction)

    def _agent2lidar(self, trajs, boxes):
        yaw = torch.atan2(boxes[..., SIN_YAW], boxes[..., COS_YAW])
        cos_yaw = torch.cos(yaw)
        sin_yaw = torch.sin(yaw)
        rot_mat_T = torch.stack(
            [
                torch.stack([cos_yaw, sin_yaw]),
                torch.stack([-sin_yaw, cos_yaw]),
            ]
        )

        trajs_lidar = torch.einsum('abcij,jkab->abcik', trajs, rot_mat_T)
        return trajs_lidar

    def graph_model(
        self,
        index,
        query,
        key=None,
        value=None,
        query_pos=None,
        key_pos=None,
        **kwargs,
    ):
        if self.decouple_attn:
            query = torch.cat([query, query_pos], dim=-1)
            if key is not None:
                key = torch.cat([key, key_pos], dim=-1)
            query_pos, key_pos = None, None
        if value is not None:
            value = self.fc_before(value)
        return self.fc_after(
            self.layers[index](
                query,
                key,
                value,
                query_pos=query_pos,
                key_pos=key_pos,
                **kwargs,
            )
        )

    def forward(
        self, 
        det_output,
        map_output,
        feature_maps,
        metas,
        anchor_encoder,
        mask,
        anchor_handler,
    ):   
        # =========== agent/map feature/anchor ===========
        instance_feature = det_output["instance_feature"] # [B, N, D]
        anchor_embed = det_output["anchor_embed"] # [B, N, D]
        det_classification = det_output["classification"][-1].sigmoid() # [B, N, 10]
        det_anchors = det_output["prediction"][-1] # [B, N, 11]
        det_confidence = det_classification.max(dim=-1).values # [B, N]
        _, (instance_feature_selected, anchor_embed_selected) = topk(
            det_confidence, self.num_det, instance_feature, anchor_embed
        )

        map_instance_feature = map_output["instance_feature"] # [B, N_M, D]
        map_anchor_embed = map_output["anchor_embed"] # [B, N_M, D]
        map_classification = map_output["classification"][-1].sigmoid() # [B, N_M, 3]
        map_anchors = map_output["prediction"][-1] # [B, N_M, 40]
        map_confidence = map_classification.max(dim=-1).values # [B, N_M]
        _, (map_instance_feature_selected, map_anchor_embed_selected) = topk(
            map_confidence, self.num_map, map_instance_feature, map_anchor_embed
        )

        bs, num_anchor, dim = instance_feature.shape
        # =========== mode anchor init ===========
        motion_anchor = self.get_motion_anchor(det_classification, det_anchors) # [B, N, MA, T, 2]
        plan_anchor = torch.tile(
            self.plan_anchor[None], (bs, 1, 1, 1, 1)
        ) # [B, 3, ME, T, 2]
        plan_anchor_delta = torch.tile(
            self.plan_anchor_delta[None], (bs, 1, 1, 1, 1)
        ) # [B, 3, ME, T, 2]

        # =========== mode endpoint pos embed init ===========
        motion_mode_pos = self.motion_anchor_encoder(gen_sineembed_for_position(motion_anchor[..., -1, :])) # [B, N, MA, D]
        plan_pos = gen_sineembed_for_position(plan_anchor[..., -1, :]) # [B, 3, ME, D]
        plan_mode_pos = self.plan_anchor_encoder(plan_pos).flatten(1, 2).unsqueeze(1) # [B, 1, 3 * ME, D]

        # =========== plan trajectory insatnce feature ===========
        plan_instance_pos = gen_sineembed_for_position(plan_anchor_delta, 128) # [B, 3, ME, T, D]
        plan_mode_query = self.plan_instance_encoder(plan_instance_pos.flatten(-2)).flatten(1, 2).unsqueeze(1) # [B, 1, 3 * ME, D]

        # ========== get ego/temporal feature/anchor ===========
        (
            ego_feature,
            ego_anchor,
            temp_instance_feature,
            temp_anchor,
            temp_mask,
        ) = self.instance_queue.get(
            det_output,
            feature_maps,
            metas,
            bs,
            mask,
            anchor_handler,
            plan_mode_query,
        )
        ego_anchor_embed = anchor_encoder(ego_anchor) # [B, ME, D]
        temp_anchor_embed = anchor_encoder(temp_anchor) # [B, N1, T, D]
        temp_instance_feature = temp_instance_feature.flatten(0, 1) # [B * N1, T, D]
        temp_anchor_embed = temp_anchor_embed.flatten(0, 1) # [B * N1, T, D]
        temp_mask = temp_mask.flatten(0, 1) # [B * N1, T]
        # KD encoder_feature 목표는 원래와 같게 ego 입력을 더하기 전 값으로 둔다
        ego_feature_memory = ego_feature.clone()
        if self.ego_status_input is not None:
            ego_feature = ego_feature + self.ego_status_encoder(
                self._ego_status_vec(metas, ego_feature)).unsqueeze(1).to(ego_feature.dtype)
        # =========== cat instance and ego ===========
        instance_feature_selected = torch.cat([instance_feature_selected, ego_feature], dim=1)
        anchor_embed_selected = torch.cat([anchor_embed_selected, ego_anchor_embed], dim=1)
        instance_feature = torch.cat([instance_feature, ego_feature], dim=1)
        anchor_embed = torch.cat([anchor_embed, ego_anchor_embed], dim=1)
        # training stage
        if self.training:
            gt_ego_fut_trajs = metas['gt_ego_fut_trajs'] # [B, T1, 2]
            gt_ego_fut_masks = metas['gt_ego_fut_masks'] # [B, T1]
            gt_agent_fut_trajs = metas['gt_agent_fut_trajs'] # B *[A, T2, 2]
            gt_agent_fut_masks = metas['gt_agent_fut_masks'] # B *[A, T2]
            gt_labels_3d = metas['gt_labels_3d'] # B *[A, 1]

            future_state = self.get_future_state(
                gt_ego_fut_trajs, gt_ego_fut_masks, gt_agent_fut_trajs, gt_agent_fut_masks, gt_labels_3d
            ) # [B, N1 + M_E, T * 2]
        else:
            future_state = None

        # =================== forward the layers ====================
        motion_classification = []
        motion_prediction = []
        planning_classification = []
        planning_prediction = []
        planning_status = []
        planning_feature = []
        planning_memory_feature = []
        planning_rollback = None
        feedback_use, feedback_meta = None, None  # 되먹임 2차 패스 기록 (아래 refine에서 채움)
        for i, op in enumerate(self.operation_order):
            if self.layers[i] is None:
                if op == "distribution":
                    sample, output_distribution = self.distribution_forward(
                        instance_feature, future_state
                    ) # [B, D1, N1 + ME], Dict
                    instance_feature, future_states_hs = self.future_states_predict(
                        sample=sample,
                        hidden_states=instance_feature,
                        current_states=instance_feature
                    ) # [B, N1 + ME, D]
                else:
                    continue
            elif op == "temp_gnn":
                instance_feature = self.graph_model(
                    i,
                    instance_feature.flatten(0, 1).unsqueeze(1),
                    temp_instance_feature,
                    temp_instance_feature,
                    query_pos=anchor_embed.flatten(0, 1).unsqueeze(1),
                    key_pos=temp_anchor_embed,
                    key_padding_mask=temp_mask,
                )
                instance_feature = instance_feature.reshape(bs, num_anchor + self.ego_fut_mode * 3, dim) # [B, N1 + ME, D]
            elif op == "gnn":
                instance_feature = self.graph_model(
                    i,
                    instance_feature,
                    instance_feature_selected,
                    instance_feature_selected,
                    query_pos=anchor_embed,
                    key_pos=anchor_embed_selected,
                ) # [B, N1 + ME, D]
            elif op == "norm" or op == "ffn":
                instance_feature = self.layers[i](instance_feature)
                if op == "ffn":
                    planning_memory_feature.append(instance_feature[:, num_anchor:])
            elif op == "cross_gnn":
                instance_feature = self.layers[i](
                    instance_feature,
                    key=map_instance_feature_selected,
                    query_pos=anchor_embed,
                    key_pos=map_anchor_embed_selected,
                )  # [B, N1 + M_E, D]
            elif op == "refine":
                planning_rollback = None  # 롤백용 1차 결과 (마지막 refine 것만 decoder가 씀)
                # 1st pass (cond=None): identical to the original refine block
                (
                    motion_cls,
                    motion_reg,
                    plan_cls,
                    plan_reg,
                    plan_status,
                    plan_query,
                ) = self._refine_once(
                    i,
                    instance_feature,
                    anchor_embed,
                    num_anchor,
                    motion_mode_pos,
                    plan_mode_pos,
                    plan_anchor_delta,
                    cond=None,
                )
                # === STEP 2: feedback 2nd pass (A 통합) ===
                # 1차 plan_cls가 불확실한 샘플만, 메타행동(말)으로 조건을 만들어 refine만 재실행
                if self.use_feedback:
                    use = self._trigger(plan_cls)  # [B] 불확실한 샘플
                    if use.any():
                        meta_idx, use = self._feedback_action(
                            use, instance_feature, num_anchor, det_confidence, det_anchors, det_classification,
                            map_instance_feature_selected, plan_query, plan_reg, plan_cls, metas,
                        )
                    # 2차 패스를 탄 샘플 기록 (평가 pkl의 feedback_used, 학습 로그용). 마지막 refine 것이 남는다
                    feedback_use, feedback_meta = use, meta_idx if use.any() else None
                    if use.any():
                        cond = self.adaln(meta_idx)  # [B] -> (g, b, a) 각 [B, 1, D]
                        if self.counterfactual_check:
                            # 롤백(B): 아래 _select로 덮어쓰기 전이라 plan_cls/plan_reg는 1차 결과
                            planning_rollback = dict(
                                classification=plan_cls,
                                prediction=plan_reg,
                                use=use,
                                mode=self.rollback_mode,
                            )
                        first = (motion_cls, motion_reg, plan_cls, plan_reg, plan_status, plan_query)
                        second = self._refine_once(
                            i,
                            instance_feature,
                            anchor_embed,
                            num_anchor,
                            motion_mode_pos,
                            plan_mode_pos,
                            plan_anchor_delta,
                            cond=cond,
                        )
                        # 트리거 + 언어 성공한 샘플만 2차 결과, 나머지는 1차 결과 그대로
                        (
                            motion_cls,
                            motion_reg,
                            plan_cls,
                            plan_reg,
                            plan_status,
                            plan_query,
                        ) = [self._select(use, s, f) for s, f in zip(second, first)]
                motion_classification.append(motion_cls)
                motion_prediction.append(motion_reg)
                planning_classification.append(plan_cls)
                planning_prediction.append(plan_reg)
                planning_status.append(plan_status)
                planning_feature.append(plan_query)

        # =========== language packet for dumps (eval only, detached, does not change any driving output) ===========
        lang_packet = None
        if self.lang_packet_dump and self.lang_packet_builder is not None and not self.training:
            ref = self.lang_packet_refine_idx
            lang_packet = self.lang_packet_builder(
                agent_feat=instance_feature[:, :num_anchor],
                agent_conf=det_confidence,
                agent_boxes=det_anchors,
                agent_labels=det_classification.argmax(dim=-1),
                ego_feat_modes=planning_feature[ref][:, 0],  # plan_query [B, 1, 3 * ME, D] -> [B, 3 * ME, D]
                plan_reg=planning_prediction[ref],
                plan_cls=planning_classification[ref],
                cmd=metas.get("gt_ego_fut_cmd") if isinstance(metas, dict) else None,
                map_feat=map_instance_feature_selected,
                ego_speed=self._ego_speed(metas),
            )

        self.instance_queue.cache_motion(instance_feature[:, :num_anchor], det_output, metas)
        self.instance_queue.cache_planning(instance_feature[:, num_anchor:], plan_status)

        motion_output = {
            "classification": motion_classification,
            "prediction": motion_prediction,
            "period": self.instance_queue.period,
            "anchor_queue": self.instance_queue.anchor_queue,
        }
        planning_output = {
            "classification": planning_classification,
            "prediction": planning_prediction,
            "feature": planning_feature,
            "encoder_feature": ego_feature_memory,
            "decoder_feature": planning_memory_feature,
            "status": planning_status,
            "period": self.instance_queue.ego_period,
            "anchor_queue": self.instance_queue.ego_anchor_queue,
        }
        if lang_packet is not None:
            planning_output["lang_packet"] = lang_packet
        # Add distribution to calculate the gradient
        if self.vae_model is True:
            planning_output["distribution"] = output_distribution
        # 롤백(B): 2차를 쓴 샘플이 있을 때만 넣음 -> 없으면 decoder는 원래 그대로
        if self.use_feedback and planning_rollback is not None:
            planning_output["rollback"] = planning_rollback
        # 되먹임: 샘플별 2차 패스 여부 [B] bool, 넣은 행동 [B] long (2차 안 탄 샘플은 -1)
        if self.use_feedback and feedback_use is not None:
            planning_output["feedback_use"] = feedback_use
            meta = torch.full_like(feedback_use, -1, dtype=torch.long)
            if feedback_meta is not None:
                meta = torch.where(feedback_use, feedback_meta, meta)
            planning_output["feedback_meta"] = meta

        return motion_output, planning_output

    def _trigger(self, plan_cls):
        """샘플마다 1차 계획이 불확실하면 True (신뢰도 최댓값 < 임계값). 불확실할 때만 언어 호출.
        plan_cls [B, 1, ME] -> [B] bool"""
        with torch.no_grad():
            conf = plan_cls.sigmoid().flatten(1)
            return conf.max(dim=1).values < self.trigger_threshold

    def _feedback_action(self, use, instance_feature, num_anchor, det_confidence, det_anchors,
                         det_classification, map_feat, plan_query, plan_reg, plan_cls, metas):
        """트리거된 샘플에 넣을 행동 (action_source에 따라).
        Returns: meta_idx [B] long, use [B] bool (행동을 못 정한 샘플은 False -> 1차 유지)"""
        if self.action_source == "gt":
            meta_idx, valid = gt_meta_action(
                self.lang_packet_builder.meta_head,
                metas["gt_ego_fut_trajs"],
                metas.get("gt_ego_fut_masks"),
            )
            return meta_idx.to(use.device), use & valid.to(use.device)
        packet = self._lang_packet(
            instance_feature, num_anchor, det_confidence, det_anchors, det_classification,
            map_feat, plan_query, plan_reg, plan_cls, metas,
        )
        if self.action_source == "rule" or (self.action_source == "mix" and not self.training):
            return packet["meta_action"].to(use.device).long(), use
        if self.action_source == "mix":
            gt_idx, gt_valid = gt_meta_action(
                self.lang_packet_builder.meta_head,
                metas["gt_ego_fut_trajs"],
                metas.get("gt_ego_fut_masks"),
            )
            meta_idx, use, _kind, st = self._mix_sampler(
                use, gt_idx, gt_valid, packet["meta_action"].long())
            self._add_mix_stats(st)
            return meta_idx, use
        return self._query_language(packet, use)

    def _add_mix_stats(self, st):
        """mix 카운트를 이번 forward 동안 누적 (refine이 여러 번이면 합산). loss()에서 log_vars로 내보내고 비운다."""
        if self._mix_stats is None:
            self._mix_stats = dict.fromkeys(MIX_STAT_KEYS, 0)
        for k, v in st.items():
            self._mix_stats[k] += v

    def _query_language(self, packet, use):
        """트리거된 샘플만 언어 모델에 묻는다 (infer_batch).
        Returns: meta_idx [B] long (미사용 샘플은 0), use [B] bool (언어 실패(None) 샘플은 False)"""
        idx = use.nonzero().flatten().tolist()
        results = self.language_model.infer_batch(
            [self._scene_input(packet, b) for b in idx]
        )
        meta_idx = torch.zeros(use.shape[0], dtype=torch.long, device=use.device)
        use = use.clone()
        for b, (m, _sentence) in zip(idx, results):
            if m is None:  # 언어 모델 실패 -> 이 샘플은 1차 결과 유지
                use[b] = False
            else:
                meta_idx[b] = int(m)
        return meta_idx, use

    @staticmethod
    def _select(use, new, old):
        """use [B] 인 샘플은 new, 나머지는 old (배치 첫 축 기준)"""
        if new is None or old is None:
            return old
        return torch.where(use.reshape([-1] + [1] * (old.dim() - 1)), new, old)

    def _lang_packet(self, instance_feature, num_anchor, det_confidence, det_anchors, det_classification,
                     map_feat, plan_query, plan_reg, plan_cls, metas):
        """C: 1차 refine 결과로 언어 패킷 (배치 전체, detach). 트리거가 걸린 때만 호출된다."""
        return self.lang_packet_builder(
            agent_feat=instance_feature[:, :num_anchor],
            agent_conf=det_confidence,
            agent_boxes=det_anchors,
            agent_labels=det_classification.argmax(dim=-1),
            ego_feat_modes=plan_query[:, 0],  # [B, 1, 3 * ME, D] -> [B, 3 * ME, D]
            plan_reg=plan_reg,
            plan_cls=plan_cls,
            cmd=metas.get("gt_ego_fut_cmd") if isinstance(metas, dict) else None,
            map_feat=map_feat,
            ego_speed=self._ego_speed(metas),
        )

    @staticmethod
    def _ego_speed(metas):
        """현재 속도 [B] (m/s) = metas["ego_status"]의 6번째 칸 (CAN bus vx, 라벨 current_speed와 같은 값·단위).
        없으면 None -> 패킷에 NaN, 언어 입력에는 'speed unknown'."""
        es = metas.get("ego_status") if isinstance(metas, dict) else None
        if es is None:
            return None
        if not torch.is_tensor(es):
            es = torch.stack([torch.as_tensor(e) for e in es])
        return es.reshape(es.shape[0], -1)[:, 6].float()

    @staticmethod
    def _scene_input(packet, b):
        """언어모듈 입력 (샘플 b 하나) = 패킷의 b번째. 텍스트/임베딩 경로 모두 같은 dict이고 변환은 C 안에서 한다."""
        return split_packet(packet, b)

    def _refine_once(
        self,
        i,
        instance_feature,
        anchor_embed,
        num_anchor,
        motion_mode_pos,
        plan_mode_pos,
        plan_anchor_delta,
        cond=None,
    ):
        """Run the refine block once (plan B: refine only, no gnn / VAE).

        cond is reserved for the feedback (adaLN) 2nd pass and is unused for now,
        so with cond=None the output is identical to the original refine block.
        """
        # get motion and planing feature
        motion_query = motion_mode_pos + (instance_feature + anchor_embed)[:, :num_anchor].unsqueeze(2) # [B, N1, MA, D]
        plan_query = plan_mode_pos + (instance_feature + anchor_embed)[:, num_anchor:].unsqueeze(1) # [B, 1, ME, D]
        # === adaLN 조건 주입 (A 통합, cond=None이면 아무 영향 없음) ===
        if cond is not None:
            gamma, beta, alpha = cond
            shape = [gamma.shape[0]] + [1] * (plan_query.dim() - 2) + [gamma.shape[-1]]
            g = gamma.reshape(shape)
            b = beta.reshape(shape)
            a = alpha.reshape(shape)
            # 식은 B의 AdaLNZero.modulate 한 곳에: q + a * ((1 + g) * LN(q) + b)
            plan_query = self.adaln.modulate(plan_query, g, b, a)
        # Only get one Status, Must to commperss in MultiModal
        ego_feature = self.ego_feature_avp(instance_feature[:, num_anchor:].permute(0, 2, 1)).permute(0, 2, 1) # [B, 1, D]
        ego_anchor_embed = self.ego_pos_avp(anchor_embed[:, num_anchor:].permute(0, 2, 1)).permute(0, 2, 1)  # [B, 1, D]
        # Need to update Memory Bank
        (
            motion_cls,
            motion_reg,
            plan_cls,
            plan_reg,
            plan_status,
        ) = self.layers[i](
            motion_query,
            plan_query,
            ego_feature,
            ego_anchor_embed,
        )
        # anchor + offset schedule
        if self.pred_delta:
            plan_delta = plan_anchor_delta.clone().flatten(1, 2).unsqueeze(1) # [B, 1, ME, T2, 2]
            plan_reg = plan_reg + plan_delta
        return motion_cls, motion_reg, plan_cls, plan_reg, plan_status, plan_query

    def get_future_state(self, gt_ego_fut_trajs, gt_ego_fut_masks, gt_agent_fut_trajs, gt_agent_fut_masks, gt_labels_3d):

        """get_future_label.
        Args:
            gt_ego_fut_trajs ([B, T1, 2]): ego future planning coordinate
            gt_ego_fut_masks ([B, T1]): ego future planning mask
            gt_agent_fut_trajs (B *[A, T2, 2]): agent future planning coordinate
            gt_agent_fut_masks (B *[A, T2]): agent future planning mask
        Returns:
            gt_trajs: [B, A+1, T * 2]
        """

        self.agent_indices = []
        # the number of agent anchor
        agent_dim = 900 
        # car, truck, bus, trailer, pedestrian
        veh_list = [0, 1, 3, 4, 8] 
        batch_size = len(gt_labels_3d)
        
        gt_fut_state_bs_list = []

        for bs in range(batch_size):
            gt_labels_3d_bs = gt_labels_3d[bs]
            gt_agent_fut_masks_bs = gt_agent_fut_masks[bs]
            gt_agent_fut_trajs_bs = gt_agent_fut_trajs[bs]
            gt_label_3d_mask_bs = torch.tensor([label in veh_list for label in gt_labels_3d_bs]).to(gt_agent_fut_masks_bs.device)
            self.agent_indices.append(torch.where(gt_label_3d_mask_bs)[0])
            if len(gt_label_3d_mask_bs) != 0:
                gt_agent_valid_trajs_bs = gt_agent_fut_trajs_bs[gt_label_3d_mask_bs][:, :6, :] # [A, T, 2]
            else:
                gt_agent_valid_trajs_bs = []

            if len(gt_agent_valid_trajs_bs) != 0 & len(gt_agent_valid_trajs_bs) < agent_dim:
                gt_fut_trajs = torch.cat(
                    (gt_agent_valid_trajs_bs,
                     torch.zeros([agent_dim - len(gt_agent_valid_trajs_bs), self.ego_fut_ts, 2], device=gt_agent_fut_masks_bs.device)), 0) # [N1, T, 2]
            else:
                gt_fut_trajs = torch.zeros([agent_dim, self.ego_fut_ts, 2], device=gt_agent_fut_masks_bs.device)

            gt_fut_state_bs_list.append(gt_fut_trajs)
        # driving demonstrations
        gt_trajs = torch.cat((torch.stack(gt_fut_state_bs_list), gt_ego_fut_trajs.unsqueeze(1).repeat(1, self.ego_fut_mode * 3, 1, 1)), dim=1)  # [B, N1 + M * 3, T, 2]

        return gt_trajs.flatten(-2, -1) # [B, N1 + ME, T * 2]


    def distribution_forward(self, present_features, future_distribution_inputs=None, noise=None):
        """
        Args:
            present_features (B, N1, C): output features of transformer model.
            future_distribution_inputs (B, N1, T * 2): the agent and ego gt trajectory in the future.
            noise: gaussian noise.
        Returns:
            sample: sample tokens from present/future distribution
            present_distribution_mu: mean value of present gaussian distribution with shape (B, S, D)
            present_distribution_log_sigma: variance of present gaussian distribution with shape (B, S, D)
            future_distribution_mu: mean value of future gaussian distribution with shape (B, S, D)
            future_distribution_log_sigma: variance of future gaussian distribution with shape (B, S, D)
        """

        BS = present_features.shape[0]
        N1 = present_features.shape[1]
        # generative model for instance
        present_mu, present_log_sigma = self.present_distribution(present_features) # [B, N1, 32]

        future_mu, future_log_sigma = None, None
        if future_distribution_inputs is not None:
            # Concatenate future labels to z_t
            if self.future_concate is True:
                future_features = torch.cat([present_features, future_distribution_inputs], dim=2)
            else:
                future_features = future_distribution_inputs
            # generative model for driving demonstrations
            future_mu, future_log_sigma = self.future_distribution(future_features) # [B, N1, 32]
         
        if noise is None:
            if self.training:
                noise = torch.randn_like(future_mu) # [B, N1, 32]
            else:
                noise = torch.randn_like(present_mu)

        if self.training:
            mu = future_mu
            sigma = torch.exp(self.log_paramter * future_log_sigma)
        else:
            mu = present_mu
            sigma = torch.exp(self.log_paramter * present_log_sigma)
        # distribution fusion
        sample = mu + sigma * noise # [B, N1, 32]

        # Spatially broadcast sample to the dimensions of present_features
        sample = sample.permute(0, 2, 1).expand(BS, self.latent_dim, N1) # [B, 32, N1]

        output_distribution = {
            'present_mu': present_mu,
            'present_log_sigma': present_log_sigma,
            'future_mu': future_mu,
            'future_log_sigma': future_log_sigma,
        }

        return sample, output_distribution


    def future_states_predict(self, sample, hidden_states, current_states):
        """
        Args:
            sample[B, 32, N1]: sample taken from present/future distribution
            hidden_states: hidden states input of autoregressive model.
            current_states: current states input of autoregressive model.
        Returns:
            states_hs: the final features combined with the generative features and current features
            future_states_hs: the generative features predicted by generate model(VAE)
        """

        BS, N1 = hidden_states.shape[:2]
        future_prediction_input = sample.unsqueeze(0).expand(self.temporal_frames, -1, -1, -1).permute(0, 1, 3, 2).contiguous() # [T, B, 32, N1]
        future_prediction_input = future_prediction_input.reshape(self.temporal_frames, -1, self.latent_dim)  # [T, B * N1, 32]
        hidden_state = hidden_states.clone().reshape(self.layer_dim, -1, self.embed_dims // self.layer_dim) # [L, B * N1, 64]
        # prediction model
        future_states = self.predict_model(future_prediction_input, hidden_state) # [T, B * N1, 256]

        if self.auto_regression:
            future_states = future_states.permute(1, 0, 2).reshape(BS, N1, -1, future_states.shape[2]) # [B, N1, T, C]
            current_states = current_states.unsqueeze(2).expand(-1, -1, self.temporal_frames, -1) # [B, N1, T, C]
        else:
            future_states = future_states.reshape(BS, N1, future_states.shape[2]) # [B, N1, 256]
        # residual blocks
        if self.with_cur:
            states_hs = current_states + future_states
        else:
            states_hs = future_states

        return states_hs, future_states

    
    def loss(self,
        motion_model_outs, 
        planning_model_outs,
        data, 
        motion_loss_cache
    ):

        loss = {}
        motion_loss = self.loss_motion(motion_model_outs, data, motion_loss_cache)
        loss.update(motion_loss)
        planning_loss = self.loss_planning(planning_model_outs, data)
        loss.update(planning_loss)
        # Calculate the gradient of the generative model
        if self.vae_model is True:
            distributioon_loss = self.loss_vae_gen(planning_model_outs['distribution'], motion_loss_cache, self.agent_indices)
            loss.update(distributioon_loss)    
        # mix: 이번 iter에 실제로 뽑힌 종류별 개수 (키에 'loss'가 없어 합산 손실에는 안 들어가고 로그에만 남음)
        if self.action_source == "mix" and self.use_feedback:
            st = self._mix_stats or dict.fromkeys(MIX_STAT_KEYS, 0)
            dev = planning_model_outs["classification"][0].device
            for k in MIX_STAT_KEYS:
                loss[f"fbmix_{k}"] = torch.tensor(float(st[k]), device=dev)
            self._mix_stats = None
        return loss

    def feature_aggregation(self,
        planning_model_outs,
        gt_ego_fut_cmd
    ):
        '''Feature alignment for knowledge distillation'''

        device = planning_model_outs['classification'][0].device
        B, M, T, D = planning_model_outs['prediction'][0].flatten(end_dim=1).shape
        cmd = gt_ego_fut_cmd.argmax(dim=-1)
        bs_indices = torch.arange(B, device=device)
        target = {}
        target['cls_weight'] = torch.ones((B), device=device).long()

        # knowledge distiilation select from command
        if self.select_command_kd:
            target['st_cls'] = planning_model_outs['classification'][0].flatten(end_dim=1).reshape(B, 3, self.ego_fut_mode)[bs_indices, cmd]
            target['tc_cls'] = planning_model_outs['teacher_classification'][0].flatten(end_dim=1).reshape(B, 3, self.ego_fut_mode)[bs_indices, cmd]
            target['st_reg'] = planning_model_outs['prediction'][0].flatten(end_dim=1).reshape(B, 3, self.ego_fut_mode, self.ego_fut_ts, 2)[bs_indices, cmd]
            target['tc_reg'] = planning_model_outs['teacher_prediction'][0].flatten(end_dim=1).reshape(B, 3, self.ego_fut_mode, self.ego_fut_ts, 2)[bs_indices, cmd]
            target['st_feat'] = planning_model_outs['feature'][0].flatten(end_dim=1).reshape(B, 3, self.ego_fut_mode, self.embed_dims)[bs_indices, cmd]
            target['tc_feat'] = planning_model_outs['teacher_feature'][0].flatten(end_dim=1).reshape(B, 3, self.ego_fut_mode, self.embed_dims)[bs_indices, cmd]
            target['st_en_feat'] = planning_model_outs['encoder_feature'].reshape(B, 3, self.ego_fut_mode, self.embed_dims)[bs_indices, cmd]
            target['tc_en_feat'] = planning_model_outs['teacher_encoder_feature'].reshape(B, 3, self.ego_fut_mode, self.embed_dims)[bs_indices, cmd]            
            target['reg_weight'] = torch.ones((B, M // 3, T, 1), device=device).long()
            target['feature_weight'] = torch.ones((B, M // 3, 1), device=device).long()
            target['feature_weight_total'] = torch.ones((B, M, 1), device=device).long()

        else:
            target['st_cls'] = planning_model_outs['classification'][0].flatten(end_dim=1)
            target['tc_cls'] = planning_model_outs['teacher_classification'][0].flatten(end_dim=1)
            target['st_reg'] = planning_model_outs['prediction'][0].flatten(end_dim=1)
            target['tc_reg'] = planning_model_outs['teacher_prediction'][0].flatten(end_dim=1)
            target['st_feat'] = planning_model_outs['feature'][0].flatten(end_dim=1)
            target['tc_feat'] = planning_model_outs['teacher_feature'][0].flatten(end_dim=1)
            target['st_en_feat'] = planning_model_outs['encoder_feature']
            target['tc_en_feat'] = planning_model_outs['teacher_encoder_feature']
            target['reg_weight'] = torch.ones((B, M, T, 1), device=device).long()
            target['feature_weight'] = torch.ones((B, M, 1), device=device).long()

        return target
    
    @force_fp32(apply_to=("model_outs"))
    def distillation_loss(self,
        planning_model_outs,
        gt_ego_fut_cmd,
    ):

        loss = {}
        target = self.feature_aggregation(planning_model_outs, gt_ego_fut_cmd)

        # Adpater for knownledge distillation
        if self.adapter_tag:
            target['st_feat'] = self.feature_adapter(target['st_feat'])

        loss['kd_loss_cls'] = self.kd_loss_cls(
            target['st_cls'],
            nn.Softmax(dim=1)(target['tc_cls']),
            weight=target['cls_weight'],
        )  

        loss['kd_loss_reg'] = self.kd_loss_reg(
            target['st_reg'],
            target['tc_reg'],
            weight=target['reg_weight'],
        )

        loss['kd_loss_feats'] = self.kd_loss_feats(
            target['st_feat'],
            target['tc_feat'],
            weight=target['feature_weight'], 
        )

        loss['kd_loss_en_feats'] = self.kd_loss_en_feats(
            target['st_en_feat'],
            target['tc_en_feat'],
            weight=target['feature_weight'],            
        )

        return loss

    @force_fp32(apply_to=("model_outs"))
    def loss_motion(self, model_outs, data, motion_loss_cache):
        cls_scores = model_outs["classification"]
        reg_preds = model_outs["prediction"]
        output = {}
        for decoder_idx, (cls, reg) in enumerate(
            zip(cls_scores, reg_preds)
        ):
            (
                cls_target, 
                cls_weight, 
                reg_pred, 
                reg_target, 
                reg_weight, 
                num_pos
            ) = self.motion_sampler.sample(
                reg,
                data["gt_agent_fut_trajs"],
                data["gt_agent_fut_masks"],
                motion_loss_cache,
            )
            num_pos = max(reduce_mean(num_pos), 1.0)

            cls = cls.flatten(end_dim=1)
            cls_target = cls_target.flatten(end_dim=1)
            cls_weight = cls_weight.flatten(end_dim=1)
            cls_loss = self.motion_loss_cls(cls, cls_target, weight=cls_weight, avg_factor=num_pos)

            reg_weight = reg_weight.flatten(end_dim=1)
            reg_pred = reg_pred.flatten(end_dim=1)
            reg_target = reg_target.flatten(end_dim=1)
            reg_weight = reg_weight.unsqueeze(-1)
            reg_pred = reg_pred.cumsum(dim=-2)
            reg_target = reg_target.cumsum(dim=-2)
            reg_loss = self.motion_loss_reg(
                reg_pred, reg_target, weight=reg_weight, avg_factor=num_pos
            )

            output.update(
                {
                    f"motion_loss_cls_{decoder_idx}": cls_loss,
                    f"motion_loss_reg_{decoder_idx}": reg_loss,
                }
            )

        return output

    @force_fp32(apply_to=("model_outs"))
    def loss_planning(self, model_outs, data):
        cls_scores = model_outs["classification"]
        reg_preds = model_outs["prediction"]
        status_preds = model_outs["status"]
        output = {}
        for decoder_idx, (cls, reg, status) in enumerate(
            zip(cls_scores, reg_preds, status_preds)
        ):
            (
                cls,
                cls_target, 
                cls_weight, 
                reg_pred, 
                reg_target, 
                reg_weight, 
            ) = self.planning_sampler.sample(
                cls,
                reg,
                data['gt_ego_fut_trajs'],
                data['gt_ego_fut_masks'],
                data,
            )
            cls = cls.flatten(end_dim=1)
            cls_target = cls_target.flatten(end_dim=1)
            cls_weight = cls_weight.flatten(end_dim=1)

            cls_loss = self.plan_loss_cls(cls, cls_target, weight=cls_weight)

            reg_weight = reg_weight.flatten(end_dim=1)
            reg_pred = reg_pred.flatten(end_dim=1)
            reg_target = reg_target.flatten(end_dim=1)
            reg_weight = reg_weight.unsqueeze(-1)

            reg_loss = self.plan_loss_reg(
                reg_pred, reg_target, weight=reg_weight
            )
            status_loss = self.plan_loss_status(status.squeeze(1), data['ego_status'])
            # reinforce learning loss
            if self.dqn_model is not None:
                planning_loss_rl = self.dqn_model(data['ego_status'], status.squeeze(1), reg_target, reg_pred, data['gt_ego_fut_cmd'])
            else:
                planning_loss_rl = torch.tensor(0.0, device=status_loss.device)

            output.update(
                {
                    f"planning_loss_cls_{decoder_idx}": cls_loss,
                    f"planning_loss_reg_{decoder_idx}": reg_loss,
                    f"planning_loss_status_{decoder_idx}": status_loss,
                    f"planning_loss_rl_{decoder_idx}": planning_loss_rl,
                }
            )


        return output

    @force_fp32(apply_to=("model_outs"))
    def post_process(
        self, 
        det_output,
        motion_output,
        planning_output,
        data,
    ):
        motion_result = self.motion_decoder.decode(
            det_output["classification"], 
            det_output["prediction"], 
            det_output.get("instance_id"),
            det_output.get("quality"),
            motion_output,
        )
        planning_result = self.planning_decoder.decode(
            det_output,
            motion_output,
            planning_output, 
            data,
        )

        return motion_result, planning_result