import logging
from typing import List, Dict, Tuple, Optional, Any
import dgl
import torch
from torch import nn
from transformers import RobertaTokenizerFast, RobertaModel, RobertaConfig
from torch.utils.checkpoint import checkpoint
from torch_geometric.nn import HGTConv, global_mean_pool
import torch.nn.functional as F
from accelerate.logging import get_logger
import torch.distributed as dist


logger = get_logger(__name__)

class FiLM(nn.Module):
    def __init__(self, d=768, delta_gamma=0.2, delta_beta=0.1):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(d, d),
            nn.ReLU(),
            nn.Linear(d, 2*d)
        )
        self.delta_gamma = delta_gamma
        self.delta_beta = delta_beta

    def forward(self, h_s, c):
        # h_s, c : [N_stmt, d]
        film = self.fc(c)                       # [N_stmt, 2d]
        gamma, beta = film.chunk(2, dim=-1)     # [N_stmt, d], [N_stmt, d]
        gamma = 1.0 + self.delta_gamma * torch.tanh(gamma)
        beta  = self.delta_beta * torch.tanh(beta)
        return gamma * h_s + beta


class ClassificationHead(nn.Module):
    """Head for sentence-level classification tasks."""
    def __init__(self,  in_dim=512):  # 新增in_dim参数，适配GNN输出的512维特征
        super().__init__()
        self.dropout = nn.Dropout(0.2)
        # 关键修改：输入维度从 config.hidden_size（768）改为 in_dim（512），适配GNN的图特征维度
        self.linear = nn.Linear(in_dim, 2 * in_dim)
        self.dense = nn.Linear(2 * in_dim, in_dim)
        self.out_proj = nn.Linear(in_dim, 1)

    def forward(self, x):
        x = self.linear(x)
        x = self.dropout(x)
        x = self.dense(x)
        x = torch.tanh(x)
        x = self.dropout(x)
        x = self.out_proj(x)
        return x


from accelerate import Accelerator
accelerator = Accelerator()
class Fp32LayerNorm(nn.LayerNorm):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = super().forward(x.float())
        return y.to(x.dtype)
class VulClassifierPyG(nn.Module):
    """
    采用DGL标准异构图输入方式的HGT分类器：
    - 动态适配图的边类型
    - 严格保持边类型顺序与图一致
    """

    def __init__(self,
                 ntypes=["Stmt", "Comment","VarOcc"],
                 in_dim=768,
                 hidden_dim=256,
                 num_layers=4,
                 ):
        super().__init__()
        self.ntypes = ntypes
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.num_heads = 4
        assert hidden_dim % self.num_heads == 0, "hidden_dim必须能被注意力头数整除"

        self.proj_dict = nn.ModuleDict({ntype: nn.Linear(in_dim, hidden_dim) for ntype in ntypes})
        # self.ntype_emb = nn.Embedding(len(ntypes), hidden_dim)
        # self.ntype2idx = {ntype: idx for idx, ntype in enumerate(ntypes)}

        #
        # self._initialized = False
        # self.etype2idx: Dict[str, int] = {}
        #


        # self.layers = nn.ModuleList()
        # self.norm1_list = nn.ModuleList()  # attention后的LayerNorm
        # self.norm2_list = nn.ModuleList()  # FFN后的LayerNorm
        # self.ffn_list = nn.ModuleList()  # 两层MLP作为FFN
        # self.drop_attn = nn.ModuleList()  # attention残差前的dropout
        # self.drop_ffn = nn.ModuleList()  # ffn残差前的dropout

        # ====== 在 __init__ 内完成 HGT 初始化（固定 schema）======
        # 你的构图里会出现的边类型（名字需与图里完全一致）
        base_edge_types = [
            ('Stmt', 'cfg', 'Stmt'),
            ('VarOcc', 'dfg', 'VarOcc'),
            ('VarOcc', 'attachesTo', 'Stmt'),
            ('Comment', 'comments_on', 'Stmt'),
            ('Stmt', 'commented_by', 'Comment'),
        ]
        # # 自环兜底（某些 batch 某层可能无入边，保证每类型至少有一种边）
        # self_loop_edges = [(t, 'self', t) for t in ntypes]
        # edge_types = base_edge_types + self_loop_edges

        metadata = (list(ntypes), base_edge_types)

        # HGT Block（简化：每层一个 HGTConv + Norm + Dropout + 激活）
        self.layers = nn.ModuleList()
        self.norms = nn.ModuleList()
        self.dropouts = nn.ModuleList()
        self.activations = nn.ModuleList()

        for _ in range(self.num_layers):
            conv = HGTConv(
                in_channels=self.hidden_dim,
                out_channels=self.hidden_dim,
                metadata=metadata,
                heads=self.num_heads,
                dropout=0.2,
                use_norm=True,  # HGT 内部 LN
            )
            self.layers.append(conv)
            self.norms.append(Fp32LayerNorm(self.hidden_dim))
            self.dropouts.append(nn.Dropout(0.2))
            self.activations.append(nn.GELU())

        # # 2. HGT Block 的组件 (现在简化)
        # self.layers = nn.ModuleList()  # HGTConv 层
        # self.norms = nn.ModuleList()  # MODIFIED: 现在每层只有一个 LayerNorm
        # self.dropouts = nn.ModuleList()  # MODIFIED: 现在每层只有一个 Dropout
        # self.activations = nn.ModuleList()  # MODIFIED: 新增激活函数列表

        self.readout = ClassificationHead(in_dim=hidden_dim * 3)

    def _initialize_layers(self, metadata: Tuple[List[str], List[Tuple[str, str, str]]]):
        # metadata (节点类型列表，边类型列表)
        """PyG的惰性初始化更简洁：直接使用metadata"""
        for _ in range(self.num_layers):
            # PyG的HGTConv直接接收metadata，无需手动计算类型数量
            conv = HGTConv(in_channels=self.hidden_dim, out_channels=self.hidden_dim,
                           metadata=metadata, heads=self.num_heads,dropout=0.2,
                           use_norm=True  # 新增：HGT内部LN，稳定训练（与外部LN不冲突，双重保障）
             )
            self.layers.append(conv)

            # # FFN和Norm层与DGL版完全相同
            # self.norm1_list.append(nn.LayerNorm(self.hidden_dim))
            # self.norm2_list.append(nn.LayerNorm(self.hidden_dim))
            # self.ffn_list.append(nn.Sequential(
            #     nn.Linear(self.hidden_dim, self.hidden_dim * 4),
            #     nn.GELU(),
            #     nn.Dropout(0.2),
            #     nn.Linear(self.hidden_dim * 4, self.hidden_dim)
            # ))
            # self.drop_attn.append(nn.Dropout(0.2))
            # self.drop_ffn.append(nn.Dropout(0.2))
            # MODIFIED: 每层只创建一个 Norm, Dropout 和 Activation
            self.norms.append(Fp32LayerNorm(self.hidden_dim))
            self.dropouts.append(nn.Dropout(0.2))
            self.activations.append(nn.GELU())  # 使用 GELU 作为激活函数

        self._initialized = True

    def forward(self,
                x_dict_in: Dict[str, torch.Tensor],
                edge_index_dict: Dict[Tuple[str, str, str], torch.Tensor],
                batch_dict: Dict[str, torch.Tensor]):

        device = next(self.parameters()).device

        # if not self._initialized:
        #     metadata = (list(x_dict_in.keys()), list(edge_index_dict.keys()))
        #     # logger.info(metadata)
        #     self._initialize_layers(metadata)
        #     self.to(device)  # 确保新层在正确设备上

        # 1. 初始特征处理 (投影 + 类型嵌入)
        x_dict = {}
        for ntype, x in x_dict_in.items():
            x = x.to(device)
            projected_x = self.proj_dict[ntype](x)
            # type_idx = torch.full((x.size(0),), self.ntype2idx[ntype], device=device, dtype=torch.long)
            x_dict[ntype] = projected_x

        def _summarize_xdict(xd):
            # 只打印关键信息，避免把大tensor刷日志
            return {k: v
                    for k, v in xd.items()}

        def _summarize_hdict(hd, x_ref):
            # 可能有 None：用 "None" 标记；有张量就打印shape
            out = {}
            for k in x_ref.keys():
                h = hd.get(k, None)
                out[k] = 'None' if h is None else h
            return out
        # 2. 逐层执行 Transformer-style Block
        #    这里的逻辑与你的DGL版完全对应，但操作的是字典，无需 to_homogeneous
        # for hgt, ln1, ln2, ffn, dp_attn, dp_ffn in zip(self.layers, self.norm1_list, self.norm2_list, self.ffn_list,
        #                                                self.drop_attn, self.drop_ffn):
        #
        #     x_res1 = x_dict  # 保存第一次残差连接的输入
        #     h_dict = hgt(x_dict, edge_index_dict)  # HGTConv直接处理字典
        #
        #     # 第一次残差连接 + Norm
        #     for ntype in x_dict.keys():
        #         x_dict[ntype] = ln1(x_res1[ntype] + dp_attn(h_dict[ntype]))
        #
        #     x_res2 = x_dict  # 保存第二次残差连接的输入
        #
        #     # FFN + 第二次残差连接 + Norm
        #     for ntype in x_dict.keys():
        #         h2 = ffn(x_dict[ntype])
        #         x_dict[ntype] = ln2(x_res2[ntype] + dp_ffn(h2))
        for hgt, norm, dropout, activation in zip(self.layers, self.norms, self.dropouts, self.activations):
            # ★ 残差用“快照”，避免同一引用导致顺序污染
            x_res = {k: v for k, v in x_dict.items()}
            # x_res = x_dict  # 保存残差连接的输入
            # logger.info("进入hgt前: %s", _summarize_xdict(x_dict))
            h_dict = hgt(x_dict, edge_index_dict)  # HGTConv
            # logger.info("进入hgt后: %s", _summarize_hdict(h_dict, x_dict))

            for ntype in x_dict.keys():
                # h = h_dict[ntype]
                h = h_dict.get(ntype, None)
                res = x_res[ntype]
                if h is None:  # ★ 无入边 → 仅残差
                    h = torch.zeros_like(res)
                h = torch.nan_to_num(h)  # ★ 清理 NaN/Inf

                # 核心计算流程
                h_dropped = dropout(h)
                sum_x = res + h_dropped
                x_norm = norm(sum_x)
                x_dict[ntype] = activation(x_norm)
            # 3) 图级读出（global_mean_pool），对缺类型用 0 填充
            # 计算更稳的 batch_size：看所有类型的最大 batch 索引
        max_idx = max((int(v.max().item()) for v in batch_dict.values() if v.numel() > 0), default=-1)
        batch_size = max_idx + 1
        # 3. 图级别读出 (使用 global_mean_pool，无需手动映射)
        pooled_features = []
        for ntype in self.ntypes:  # 按预设顺序拼接
            if ntype in x_dict and x_dict[ntype].numel() > 0:
                pooled = global_mean_pool(x_dict[ntype], batch_dict[ntype])
                pooled_features.append(pooled)
            else:
                # batch_size = batch_dict[self.ntypes[0]].max().item() + 1
                pooled_features.append(torch.zeros(batch_size, self.hidden_dim, device=device))

        graph_repr = torch.cat(pooled_features, dim=-1)
        graph_repr = F.layer_norm(graph_repr, (graph_repr.size(-1),))
        # 4. 分类
        return self.readout(graph_repr)


class DirectClassifier(nn.Module):
    """直接分类器：去掉GNN，直接基于CodeBERT输出进行分类"""

    def __init__(self,
                 ntypes=["Stmt", "Comment", "VarOcc"],
                 in_dim=768,
                 hidden_dim=256,
                 ):
        super().__init__()
        self.ntypes = ntypes
        self.hidden_dim = hidden_dim

        # 节点类型投影
        self.proj_dict = nn.ModuleDict({
            ntype: nn.Linear(in_dim, hidden_dim)
            for ntype in ntypes
        })

        # 分类头：输入是所有节点类型特征的拼接
        self.readout = ClassificationHead(
            in_dim=hidden_dim * len(ntypes)
        )

    def forward(self,
                x_dict_in: Dict[str, torch.Tensor],
                batch_dict: Dict[str, torch.Tensor]):
        """
        直接基于节点特征进行分类，不经过GNN
        """
        device = next(self.parameters()).device

        # 1. 特征投影
        x_dict = {}
        for ntype, x in x_dict_in.items():
            x = x.to(device)
            x_dict[ntype] = self.proj_dict[ntype](x)

        # 2. 图级别读出：对每种节点类型进行池化
        pooled_features = []
        for ntype in self.ntypes:  # 按预设顺序拼接
            if ntype in x_dict and x_dict[ntype].numel() > 0:
                # 对每个图进行平均池化
                pooled = F.layer_norm(
                    global_mean_pool(x_dict[ntype], batch_dict[ntype]),
                    normalized_shape=(self.hidden_dim,)
                )
                pooled_features.append(pooled)
            else:
                # 如果没有该类型的节点，使用零向量
                batch_size = batch_dict[self.ntypes[0]].max().item() + 1
                pooled_features.append(torch.zeros(batch_size, self.hidden_dim, device=device))

        # 拼接所有节点类型的池化特征
        graph_repr = torch.cat(pooled_features, dim=-1)

        # 3. 分类
        return self.readout(graph_repr)


class UnifiedPyGModel(nn.Module):

    def __init__(self, codebert_path,  ntypes=["Stmt", "Comment","VarOcc"],hidden_dim=256, out_dim=128, num_layers=4,finetune_layers=12):
        super().__init__()

        self.tokenizer = RobertaTokenizerFast.from_pretrained(codebert_path)
        special_tokens = {"additional_special_tokens": ["[VAR]", "[ROLE]"]}
        self.tokenizer.add_special_tokens(special_tokens)
        # 1. 加载模型配置
        config = RobertaConfig.from_pretrained(codebert_path)
        config.hidden_dropout_prob = 0.3
        config.num_labels = 1
        config.gradient_checkpointing = False
        self.codebert = RobertaModel.from_pretrained(codebert_path, config=config)
        self.codebert.resize_token_embeddings(len(self.tokenizer))
        for param in self.codebert.parameters():
            param.requires_grad = True
        # self._set_partial_finetune(finetune_layers)
        # 2. GNN分类器
        self.gnn_classifier = VulClassifierPyG(
            ntypes=ntypes,
            in_dim=768,
            hidden_dim=hidden_dim,
            num_layers=num_layers
        )
        # 3. 直接分类器（无GNN）
        self.classifier = DirectClassifier(
            ntypes=ntypes,
            in_dim=768,
            hidden_dim=hidden_dim
        )
        # # 3. baseline: 不用GNN时的 readout+分类头
        # #self.readout = GraphReadout(in_dim=768)
        # self.cls_head = ClassificationHead(in_dim=768)



        # self.classifier = RobertaClassificationHead(config)
        self.pos_sample_weight = 1.2
        self._use_fp16 = True  # 强制启用混合精度
        self.chunk_size = 16  # 微批大小
        self._bce = None
        # self.film = FiLM(d=768, delta_gamma=0.2, delta_beta=0.1)
        # self.lambda_film_reg = 1e-4  # 正则防止调制过强
    def print_memory_usage(self,stage):
        allocated = torch.cuda.memory_allocated() / 1024 ** 3  # GB
        cached = torch.cuda.memory_reserved() / 1024 ** 3
        print(f"[{stage}] 已分配: {allocated:.2f}GB, 缓存: {cached:.2f}GB")


    # 未启用 部分微调
    def _set_partial_finetune(self, finetune_layers=2):
        """
        仅解冻CodeBERT顶层N层Transformer和池化层参数
        :param finetune_layers: 要微调的顶层Transformer层数
        """
        # 先冻结所有参数
        for param in self.codebert.parameters():
            param.requires_grad = False
            # 新增：解冻嵌入层（包括token嵌入、位置嵌入等）
        for param in self.codebert.embeddings.parameters():
            param.requires_grad = True
            # param.lr_scale = 0.1  # 嵌入层用较小学习率（与预训练保持一致）

        # 解冻顶层N层Transformer（layerNorm+attention+intermediate）
        total_layers = self.codebert.config.num_hidden_layers  # CodeBERT默认12层
        start_layer = max(0, total_layers - finetune_layers)  # 起始层索引
        for layer in self.codebert.encoder.layer[start_layer:]:
            for param in layer.parameters():
                param.requires_grad = True
                # param.lr_scale = 0.1

        # 解冻池化层
        for param in self.codebert.pooler.parameters():
            param.requires_grad = True
            # param.lr_scale = 0.1  # 池化层也用较小学习率

        # 打印微调参数统计
        trainable_params = sum(p.numel() for p in self.codebert.parameters() if p.requires_grad)
        total_params = sum(p.numel() for p in self.codebert.parameters())
        print(
            f"CodeBERT部分微调：解冻顶层{finetune_layers}层 + 池化层，可训练参数 {trainable_params}/{total_params} ({trainable_params / total_params:.1%})")

    def forward(self, batch):
        # self.print_memory_usage("进入forward")

        device = next(self.parameters()).device

        # 从batch字典中提取数据
        x_dict = batch['x_dict']
        mask_dict = batch['mask_dict']
        edge_index_dict = {k: v.to(device) for k, v in batch['edge_index_dict'].items()}
        # 对每个图的每种节点类型，给该类型的所有节点分配当前图的索引
        batch_dict = {k: v.to(device) for k, v in batch['batch_dict'].items()}
        labels = batch.get('labels')
        if labels is not None:
            labels = labels.to(device)

        # 动态调整编码批次大小的逻辑保持不变
        total_nodes = sum(v.shape[0] for v in x_dict.values())
        self.chunk_size = 8 if total_nodes > 500 else 32

        # 按节点类型分别进行编码
        encoded_x_dict = {}
        # for ntype in self.gnn_classifier.ntypes:
        for ntype in self.classifier.ntypes:
            if ntype in x_dict and x_dict[ntype].numel() > 0:
                input_ids = x_dict[ntype].to(device)
                attention_mask = mask_dict[ntype].to(device)
                encoded_x_dict[ntype] = self._encode_nodes_in_chunks(input_ids, attention_mask)
            else:  # 如果batch中没有某种节点，创建一个空的tensor
                encoded_x_dict[ntype] = torch.empty(0, 768, device=device)

        # logger.info(encoded_x_dict)
        # 调用PyG GNN分类器
        logits = self.gnn_classifier(
            x_dict_in=encoded_x_dict,
            edge_index_dict=edge_index_dict,
            batch_dict=batch_dict
        )
        # logits = self.classifier(
        #     x_dict_in=encoded_x_dict,
        #     batch_dict=batch_dict
        # )

        # 损失计算逻辑保持不变
        if labels is not None:
            if self._bce is None:
                pos_w = torch.tensor([self.pos_sample_weight], device=logits.device, dtype=logits.dtype)
                self._bce = torch.nn.BCEWithLogitsLoss(pos_weight=pos_w)
            loss = self._bce(logits.view(-1, 1), labels.float().view(-1, 1))
            return loss, logits.squeeze(-1)

        return logits.squeeze(-1)

    def _encode_nodes_in_chunks(self, input_ids, attention_mask):
        """
        核心优化：微批切分+非重入式Checkpoint编码节点
        显存占用仅为单批次大小，解决Stmt节点编码爆显存问题
        """

        # 定义Checkpoint可用的前向函数
        def _checkpoint_forward(encoder, ids_chunk, mask_chunk):
            outputs = encoder(
                input_ids=ids_chunk,
                attention_mask=mask_chunk,
                output_hidden_states=True,
                output_attentions=False,
                return_dict=True
            )
            # return outputs.last_hidden_state[:, 0]
            full_hidden = outputs.hidden_states[-1]  # [chunk_size, seq_len, 768]
            # 掩码平均池化
            mask_expanded = mask_chunk.unsqueeze(-1).expand(full_hidden.size()).float()
            sum_hidden = torch.sum(full_hidden * mask_expanded, dim=1)
            sum_mask = torch.clamp(mask_expanded.sum(dim=1), min=1e-9)
            avg_hidden = sum_hidden / sum_mask  # 平均后：[chunk_size, 768]

            return avg_hidden
        all_features = []
        total_nodes = input_ids.shape[0]
        if total_nodes == 0:
            return torch.empty(0, 768, device=input_ids.device)

        # 梯度上下文：训练且有可训练参数时启用梯度
        requires_grad = self.training and any(p.requires_grad for p in self.codebert.parameters())
        grad_context = torch.enable_grad() if requires_grad else torch.no_grad()

        # 混合精度上下文
        fp16_context = torch.cuda.amp.autocast(dtype=torch.float16) if self._use_fp16 else contextlib.nullcontext()

        with grad_context, fp16_context:
            for start in range(0, total_nodes, self.chunk_size):
                end = min(start + self.chunk_size, total_nodes)
                ids_chunk = input_ids[start:end]
                mask_chunk = attention_mask[start:end]

                # 非重入式Checkpoint：显存占用=单批次大小，兼容DDP
                chunk_features = checkpoint(
                    _checkpoint_forward,
                    self.codebert,  # 编码器作为参数传入
                    ids_chunk,
                    mask_chunk,
                    use_reentrant=False  # 关键：避免DDP下的内存泄漏
                )
                all_features.append(chunk_features)

                # 强制释放当前批次的中间变量
                del ids_chunk, mask_chunk, chunk_features
                torch.cuda.empty_cache()
                torch.cuda.synchronize()  # 等待GPU操作完成，确保显存释放

        # 拼接所有批次结果
        return torch.cat(all_features, dim=0)



class RobertaClassificationHead(nn.Module):
    """Head for sentence-level classification tasks."""

    def __init__(self, config):
        super().__init__()
        self.dropout = nn.Dropout(0.2)
        self.linear = nn.Linear(1 * config.hidden_size, 2 * config.hidden_size)
        self.dense = nn.Linear(2 * config.hidden_size, config.hidden_size)
        self.out_proj = nn.Linear(config.hidden_size, 1)

    def forward(self, x):
        x = self.linear(x)
        x = self.dropout(x)
        x = self.dense(x)
        # ------------- mlp ----------------------
        x = torch.tanh(x)
        x = self.dropout(x)
        x = self.out_proj(x)

        return x


"""
分块编码 源代码，不经过GNN
"""
# class UnifiedDGLModel(nn.Module):
#     """
#     保留所有原图相关代码（不删除），但默认仅使用源代码进行分类
#     源代码处理逻辑与他的模型完全一致（除交叉注意力外）
#     """
#
#     def __init__(self, codebert_path, etypes, hidden_dim=256, out_dim=128, num_layers=2, finetune_layers=12,
#                  block_size=512):
#         super().__init__()
#
#         # -------------------------- 1. 原模型初始化（完全保留，新增必要组件） --------------------------
#         self.tokenizer = RobertaTokenizerFast.from_pretrained(codebert_path)
#
#         config = RobertaConfig.from_pretrained(codebert_path)
#         config.gradient_checkpointing = False
#         # 关键修改1：开启hidden_states输出，用于获取最后一层全序列token
#         config.output_hidden_states = True
#         self.codebert = RobertaModel.from_pretrained(codebert_path, config=config)
#         self.codebert.resize_token_embeddings(len(self.tokenizer))
#
#         for param in self.codebert.parameters():
#             param.requires_grad = True
#
#         self.classifier = RobertaClassificationHead(config)
#
#         self.pos_sample_weight = 1.2
#         self._use_fp16 = True
#         self.chunk_size = 16
#         self.block_size = block_size
#
#     def print_memory_usage(self, stage):
#         allocated = torch.cuda.memory_allocated() / 1024 ** 3  # GB
#         cached = torch.cuda.memory_reserved() / 1024 ** 3
#         print(f"[{stage}] 已分配: {allocated:.2f}GB, 缓存: {cached:.2f}GB")
#
#     # def _set_partial_finetune(self, finetune_layers=2):
#     #     """保留原微调逻辑（完全不变）"""
#     #     for param in self.codebert.parameters():
#     #         param.requires_grad = False
#     #     for param in self.codebert.embeddings.parameters():
#     #         param.requires_grad = True
#     #     total_layers = self.codebert.config.num_hidden_layers
#     #     start_layer = max(0, total_layers - finetune_layers)
#     #     for layer in self.codebert.encoder.layer[start_layer:]:
#     #         for param in layer.parameters():
#     #             param.requires_grad = True
#     #     for param in self.codebert.pooler.parameters():
#     #         param.requires_grad = True
#     #     trainable_params = sum(p.numel() for p in self.codebert.parameters() if p.requires_grad)
#     #     total_params = sum(p.numel() for p in self.codebert.parameters())
#     #     print(
#     #         f"CodeBERT部分微调：解冻顶层{finetune_layers}层 + 池化层，可训练参数 {trainable_params}/{total_params} ({trainable_params / total_params:.1%})")
#
#     # -------------------------- 新增：源代码处理逻辑（与他的模型一致） --------------------------
#     def _preprocess_source_code(self, source_code_list):
#         """处理源代码字符串，与他的convert_examples_to_features完全一致"""
#         processed_input_ids = []
#         for code in source_code_list:
#             # 1. 字符串预处理（去多余空格）
#             code_clean = ' '.join(code.split())
#             # 2. Tokenize并截断（预留4个特殊token位置）
#             code_tokens = self.tokenizer.tokenize(code_clean)[:self.block_size - 4]
#             # 3. 构造特殊token格式：[CLS]<encoder_only>[SEP]代码[SEP]
#             source_tokens = [self.tokenizer.cls_token, "<encoder_only>", self.tokenizer.sep_token] + code_tokens + [
#                 self.tokenizer.sep_token]
#             # 4. 转换为ID并补全到block_size
#             source_ids = self.tokenizer.convert_tokens_to_ids(source_tokens)
#             padding_length = self.block_size - len(source_ids)
#             source_ids += [self.tokenizer.pad_token_id] * padding_length
#             processed_input_ids.append(source_ids)
#         return torch.tensor(processed_input_ids, dtype=torch.long)
#
#
#     def _encode_nodes_in_chunks(self, input_ids, attention_mask):
#         def _checkpoint_forward(encoder, ids_chunk, mask_chunk):
#             outputs = encoder(
#                 input_ids=ids_chunk,
#                 attention_mask=mask_chunk,
#                 output_hidden_states=True,
#                 return_dict=True
#             )
#
#             full_hidden = outputs.hidden_states[-1][:, :, :]
#
#             #  [chunk_size, seq_len] 扩展为 [chunk_size, seq_len, 768]
#             mask_expanded = mask_chunk.unsqueeze(-1).expand(full_hidden.size()).float()
#             sum_hidden = torch.sum(full_hidden * mask_expanded, dim=1)  # 按序列维度求和
#             # 仅对非 pad 位置的隐藏态求和
#             sum_mask = torch.clamp(mask_expanded.sum(dim=1), min=1e-9)
#             avg_hidden = sum_hidden / sum_mask  # 平均后：[chunk_size, 768]
#             return avg_hidden  # 返回平均特征，与原逻辑输出形状一致
#
#         all_features = []
#         total_samples = input_ids.shape[0]
#         if total_samples == 0:
#             return torch.empty(0, 768, device=input_ids.device)
#
#         requires_grad = self.training and any(p.requires_grad for p in self.codebert.parameters())
#         grad_context = torch.enable_grad() if requires_grad else torch.no_grad()
#         fp16_context = torch.cuda.amp.autocast(dtype=torch.float16) if self._use_fp16 else contextlib.nullcontext()
#
#         with grad_context, fp16_context:
#             for start in range(0, total_samples, self.chunk_size):
#                 end = min(start + self.chunk_size, total_samples)
#                 ids_chunk = input_ids[start:end]
#                 mask_chunk = attention_mask[start:end]
#
#                 # chunk_features = checkpoint(
#                 #     _checkpoint_forward,
#                 #     self.codebert,
#                 #     ids_chunk,
#                 #     mask_chunk,
#                 #     use_reentrant=False
#                 # )
#                 # 直接前向
#                 chunk_features = _checkpoint_forward(self.codebert, ids_chunk, mask_chunk)
#                 all_features.append(chunk_features)
#
#                 del ids_chunk, mask_chunk, chunk_features
#                 torch.cuda.empty_cache()
#                 torch.cuda.synchronize()
#
#         return torch.cat(all_features, dim=0)
#
#     def forward(self, batch):
#         # 仅使用源代码进行分类（核心逻辑）
#         device = next(self.parameters()).device
#         labels = batch.get('labels')
#         # 从batch获取源代码（func字段）
#         source_code_list = batch['func']  # 你新增的源代码属性
#
#         # 1. 预处理源代码
#         source_input_ids = self._preprocess_source_code(source_code_list).to(device)
#         source_attention_mask = source_input_ids.ne(1).float().to(device)
#         # 返回[CLS]特征（[batch_size, 768]）
#         source_cls_features = self._encode_nodes_in_chunks(source_input_ids, source_attention_mask)
#         # source_feature = torch.max(source_cls_features, dim=1)[0]  # [batch_size, 768]
#
#         # 4. 分类计算
#         logits = self.classifier(source_cls_features)
#         prob = torch.sigmoid(logits)
#
#         # 5. 损失计算（与他的模型一致）
#         if labels is not None:
#             labels = labels.float().to(device)
#             loss = 1.2 * torch.log(prob[:, 0] + 1e-10) * labels + torch.log((1 - prob)[:, 0] + 1e-10) * (1 - labels)
#             loss = -loss.mean()
#             return loss, logits.squeeze(-1)
#         return logits.squeeze(-1)


"""
直接编码，不分块
"""
# class UnifiedDGLModel(nn.Module):
#     """
#     保留所有原图相关代码（不删除），但默认仅使用源代码进行分类
#     源代码处理逻辑与他的模型完全一致（除交叉注意力外）
#     编码方式修改为：参考Model的CodeBERT直接编码（无分块）
#     """
#
#     def __init__(self, codebert_path, etypes, hidden_dim=256, out_dim=128, num_layers=2, finetune_layers=12,
#                  block_size=512):
#         super().__init__()
#
#         self.tokenizer = RobertaTokenizerFast.from_pretrained(codebert_path)
#
#         config = RobertaConfig.from_pretrained(codebert_path)
#         config.gradient_checkpointing = False
#         config.output_hidden_states = True
#         self.codebert = RobertaModel.from_pretrained(codebert_path, config=config)  # CodeBERT作为encoder
#         self.codebert.resize_token_embeddings(len(self.tokenizer))
#         for param in self.codebert.parameters():
#             param.requires_grad = True
#
#         self.classifier = RobertaClassificationHead(config)
#
#         self.pos_sample_weight = 1.2
#         self._use_fp16 = True
#         self.block_size = block_size
#
#     def print_memory_usage(self, stage):
#         allocated = torch.cuda.memory_allocated() / 1024 ** 3  # GB
#         cached = torch.cuda.memory_reserved() / 1024 ** 3
#         print(f"[{stage}] 已分配: {allocated:.2f}GB, 缓存: {cached:.2f}GB")
#
#
#     def _preprocess_source_code(self, source_code_list):
#         """保留原源代码预处理逻辑（完全不变，与他的convert_examples_to_features一致）"""
#         processed_input_ids = []
#         for code in source_code_list:
#             # 1. 字符串预处理（去多余空格）
#             code_clean = ' '.join(code.split())
#             # 2. Tokenize并截断（预留4个特殊token位置）
#             code_tokens = self.tokenizer.tokenize(code_clean)[:self.block_size - 4]
#             # 3. 构造特殊token格式：[CLS]<encoder_only>[SEP]代码[SEP]
#             source_tokens = [self.tokenizer.cls_token, "<encoder_only>", self.tokenizer.sep_token] + code_tokens + [
#                 self.tokenizer.sep_token]
#             source_ids = self.tokenizer.convert_tokens_to_ids(source_tokens)
#             padding_length = self.block_size - len(source_ids)
#             source_ids += [self.tokenizer.pad_token_id] * padding_length
#             processed_input_ids.append(source_ids)
#         return torch.tensor(processed_input_ids, dtype=torch.long)
#
#     def forward(self, batch):
#         device = next(self.parameters()).device
#         labels = batch.get('labels')
#         source_code_list = batch['func']
#
#         source_input_ids = self._preprocess_source_code(source_code_list).to(device)
#
#
#         source_attention_mask = source_input_ids.ne(1).float().to(device)
#         with torch.cuda.amp.autocast(dtype=torch.float16) if self._use_fp16 else contextlib.nullcontext():
#             outputs = self.codebert(
#                 input_ids=source_input_ids,
#                 attention_mask=source_attention_mask,
#                 output_hidden_states=True,
#                 output_attentions=False,
#                 return_dict=True
#             )
#             source_hidden_last = outputs.hidden_states[-1]  # shape: [batch_size, seq_len, 768]
#
#         mask_expanded = source_attention_mask.unsqueeze(-1).expand(source_hidden_last.size()).float()
#         sum_hidden = torch.sum(source_hidden_last * mask_expanded, dim=1)
#         sum_mask = torch.clamp(mask_expanded.sum(dim=1), min=1e-9)
#         source_feature = sum_hidden / sum_mask  # 平均池化：[batch_size, 768]
#
#         logits = self.classifier(source_feature)
#         prob = torch.sigmoid(logits)
#
#         if labels is not None:
#             labels = labels.float().to(device)
#             loss = 1.2 * torch.log(prob[:, 0] + 1e-10) * labels + torch.log((1 - prob)[:, 0] + 1e-10) * (1 - labels)
#             loss = -loss.mean()
#             return loss, logits.squeeze(-1)
#         return logits.squeeze(-1)