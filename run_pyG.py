from __future__ import absolute_import, division, print_function

from torch_geometric.data import Batch
import sys
import json
import random
import logging
import argparse
import numpy as np
import multiprocessing
sys.path.append('./parser')

from tqdm import tqdm
from hacg_pipeline_dgl import *

from sklearn.metrics import f1_score, precision_score, recall_score
from torch.utils.data import DataLoader, Dataset, SequentialSampler, RandomSampler
from transformers import (AdamW, get_linear_schedule_with_warmup,
                          BertConfig, BertForMaskedLM, BertTokenizer,
                          GPT2Config, GPT2LMHeadModel, GPT2Tokenizer,
                          OpenAIGPTConfig, OpenAIGPTLMHeadModel, OpenAIGPTTokenizer,
                          RobertaConfig, RobertaForSequenceClassification, RobertaTokenizer,RobertaModel,
                          DistilBertConfig, DistilBertForMaskedLM, DistilBertTokenizer)

# 【Accelerate 修改】导入核心库
from accelerate import Accelerator
from accelerate.logging import get_logger
from accelerate.utils import set_seed, DistributedDataParallelKwargs
from model_pyG import UnifiedPyGModel
from torch_geometric.data import HeteroData  # PyG迁移修改：导入HeteroData
import torch  # PyG迁移修改：用于处理batch_dict
from torch_geometric.loader.dataloader import default_collate
from torch.utils.data._utils.collate import default_collate as torch_default_collate

cpu_cont = multiprocessing.cpu_count()
logger = get_logger(__name__)

# 预训练模型类型映射
MODEL_CLASSES = {
    'gpt2': (GPT2Config, GPT2LMHeadModel, GPT2Tokenizer),  # GPT2模型配置（论文未使用，属扩展）
    'openai-gpt': (OpenAIGPTConfig, OpenAIGPTLMHeadModel, OpenAIGPTTokenizer),  # OpenAI GPT（论文未使用）
    'bert': (BertConfig, BertForMaskedLM, BertTokenizer),  # BERT模型配置（论文基线模型基础）
    'roberta': (RobertaConfig, RobertaModel, RobertaTokenizer),  # RoBERTa模型配置（论文中VulBERTa基线的基础）
    'distilbert': (DistilBertConfig, DistilBertForMaskedLM, DistilBertTokenizer)  # DistilBERT（论文未使用，属轻量扩展）
}



skipped_samples_log = []


class PyGGraphDataset(Dataset):  # PyG迁移修改：类名改为PyGGraphDataset
    def __init__(self, args, file_path, accelerator):
        self.args = args
        self.samples = []
        self.skipped_count = 0
        self.skipped_samples_log = []
        # 在主进程中显示加载进度条（原有逻辑不变）
        with accelerator.main_process_first():
            logger.info(f"Loading PyG graph dataset from {file_path}")
            with open(file_path, 'r', encoding='utf-8') as f:
                for line in tqdm(f, desc="Loading Preprocessed Samples", disable=not accelerator.is_local_main_process):
                    try:
                        js = json.loads(line)
                        sample_idx = js.get("idx", f"unknown_{len(self.samples) + self.skipped_count}")
                    except json.JSONDecodeError as e:
                        logger.warning(f"Sample JSON decode error: {str(e)}, skipping")
                        self.skipped_count += 1
                        continue

                    try:
                        # PyG迁移修改：加载PyG图（替代DGL.load_graphs）
                        graph_save_path = js["graph_path"]
                        pyg_data = torch.load(graph_save_path)  # 直接加载HeteroData
                        assert isinstance(pyg_data, HeteroData), f"Loaded graph is not PyG HeteroData: {type(pyg_data)}"

                        # 样本过滤逻辑完全不变（依赖meta信息，与图格式无关）
                        meta = js["meta"]
                        if meta['num_stmts'] == 0 or meta['num_comments'] == 0 or meta['num_varoccs'] == 0:
                            self.skipped_count += 1
                            continue
                        total_nodes = meta['num_stmts'] + meta['num_comments'] + meta['num_varoccs']
                        if total_nodes > args.max_nodes_in_graph:
                            self.skipped_count += 1
                            continue
                        # 对每个样本 js / pyg_data
                        assert len(js["stmt_input_ids"]) == pyg_data['Stmt'].num_nodes
                        assert len(js["comment_input_ids"]) == pyg_data['Comment'].num_nodes
                        assert len(js["var_input_ids"]) == pyg_data['VarOcc'].num_nodes
                        # PyG迁移修改：存储PyG图（替代DGL图g）
                        self.samples.append({
                            'pyg_data': pyg_data,  # 键从'g'改为'pyg_data'，明确是PyG图
                            'func': js['func'],
                            'choices': js['choices'],
                            'stmt_input_ids': js["stmt_input_ids"],
                            'stmt_attention_masks': js["stmt_attention_masks"],
                            "var_input_ids": js["var_input_ids"],
                            "var_attention_masks": js["var_attention_masks"],
                            'comment_input_ids': js["comment_input_ids"],
                            'comment_attention_masks': js["comment_attention_masks"],
                            'label': torch.tensor(js["target"], dtype=torch.float32),
                            'meta': meta  # 新增：保留meta，用于collate时生成batch_dict
                        })


                    except Exception as e:
                        logger.warning(f"Failed to process sample {js.get('idx', 'unknown')}: {str(e)}")
                        self.skipped_count += 1
                        continue

            # self.samples = self.samples[:10]
    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]

    @staticmethod
    def collate_fn_factory(tokenizer):
        def _pad(enc_list):
            return tokenizer.pad(enc_list, padding=True, return_tensors='pt')

        def collate_fn(batch):
            # 1) 拆分：PyG图 vs 其他信息
            pyg_list = [b['pyg_data'] for b in batch]
            # other_info = [{k: v for k, v in b.items() if k != 'pyg_data'} for b in batch]

            # 2) 智能合批：
            #    - 对pyg_list，default_collate会执行PyG的图合并逻辑
            #    - 对other_info，default_collate会执行PyTorch的标准合并逻辑
            # 2) 正确合批
            batched_data: HeteroData = Batch.from_data_list(pyg_list)  # ✅ PyG 的批处理
            # batched_other = torch_default_collate(other_info)
            # 3) 手动收集“尺寸固定的字段” & “保持list的字段”
            #    不要对 other_info 用 default_collate（里面有变长列表）
            labels = torch.stack([b['label'] for b in batch])  # [B]
            funcs = [b['func'] for b in batch]  # list
            choices = [b['choices'] for b in batch]  # list
            metas = [b['meta'] for b in batch]  # list[dict]

            # 4) 将三种节点类型的 token 列表扁平化（跨样本拼一起），再 pad
            #    —— 避免 default_collate 的“等长”限制
            stmt_input_ids = [ids for b in batch for ids in b['stmt_input_ids']]
            stmt_attention_masks = [msk for b in batch for msk in b['stmt_attention_masks']]
            comment_input_ids = [ids for b in batch for ids in b['comment_input_ids']]
            comment_attention_masks = [msk for b in batch for msk in b['comment_attention_masks']]
            var_input_ids = [ids for b in batch for ids in b['var_input_ids']]
            var_attention_masks = [msk for b in batch for msk in b['var_attention_masks']]
            # 5) tokenizer.pad 生成等长批（返回张量）
            stmt_encoding = tokenizer.pad(
                {'input_ids': stmt_input_ids, 'attention_mask': stmt_attention_masks},
                padding=True, return_tensors='pt'
            )
            cmt_encoding = tokenizer.pad(
                {'input_ids': comment_input_ids, 'attention_mask': comment_attention_masks},
                padding=True, return_tensors='pt'
            )
            var_encoding = tokenizer.pad(
                {'input_ids': var_input_ids, 'attention_mask': var_attention_masks},
                padding=True, return_tensors='pt'
            )

            x_dict = {
                'Stmt': stmt_encoding['input_ids'],
                'Comment': cmt_encoding['input_ids'],
                'VarOcc': var_encoding['input_ids'],
            }
            mask_dict = {
                'Stmt': stmt_encoding['attention_mask'],
                'Comment': cmt_encoding['attention_mask'],
                'VarOcc': var_encoding['attention_mask'],
            }

            # # 3) 从合批结果中提取信息
            # labels = batched_other['label']
            # funcs = batched_other['func']
            # choices = batched_other['choices']
            # metas = batched_other['meta']
            # stmt_input_ids = batched_other['stmt_input_ids']
            # stmt_attention_masks = batched_other['stmt_attention_masks']
            # var_input_ids = batched_other['var_input_ids']
            # var_attention_masks = batched_other['var_attention_masks']
            # comment_input_ids = batched_other['comment_input_ids']
            # comment_attention_masks = batched_other['comment_attention_masks']

            # 4) 构建 batch_dict（从 batched_data 自带的 .batch 属性取，最稳）
            batch_dict = {}
            for ntype in ['Stmt', 'Comment', 'VarOcc']:
                # 优先使用PyG生成的batch向量
                if 'batch' in batched_data[ntype]:
                    batch_dict[ntype] = batched_data[ntype].batch
                else:  # 兜底：万一没有（如batch_size=1），自己按meta构造
                    counts = [m[f'num_{ntype.lower()}s'] for m in metas]
                    idxs = []
                    for i, c in enumerate(counts):
                        idxs.extend([i] * c)
                    batch_dict[ntype] = torch.tensor(idxs, dtype=torch.long)

            # # 5) 构建 x_dict / mask_dict
            # #    展平 default_collate 产生的嵌套列表
            # flat_stmt = {
            #     'input_ids': [ids for sublist in stmt_input_ids for ids in sublist],
            #     'attention_mask': [msk for sublist in stmt_attention_masks for msk in sublist],
            # }
            # flat_cmt = {
            #     'input_ids': [ids for sublist in comment_input_ids for ids in sublist],
            #     'attention_mask': [msk for sublist in comment_attention_masks for msk in sublist],
            # }
            # flat_var = {
            #     'input_ids': [ids for sublist in var_input_ids for ids in sublist],
            #     'attention_mask': [msk for sublist in var_attention_masks for msk in sublist],
            # }
            # stmt_encoding = _pad(flat_stmt)
            # cmt_encoding = _pad(flat_cmt)
            # var_encoding = _pad(flat_var)
            #
            # x_dict = {
            #     'Stmt': stmt_encoding['input_ids'],
            #     'Comment': cmt_encoding['input_ids'],
            #     'VarOcc': var_encoding['input_ids'],
            # }
            # mask_dict = {
            #     'Stmt': stmt_encoding['attention_mask'],
            #     'Comment': cmt_encoding['attention_mask'],
            #     'VarOcc': var_encoding['attention_mask'],
            # }

            # 6) 构建 edge_index_dict（直接来自batched_data，并兜底空关系）
            edge_index_dict = dict(batched_data.edge_index_dict)
            # 确保metadata里所有关系类型都存在key，即使当前batch没有边
            node_types, edge_types = batched_data.metadata()
            dev = batch_dict[node_types[0]].device
            for rel in edge_types:
                if rel not in edge_index_dict:
                    edge_index_dict[rel] = torch.empty(2, 0, dtype=torch.long, device=dev)

            # x_dict 的节点数要和 batched_data 每类型节点数一致
            assert x_dict['Stmt'].size(0) == batched_data['Stmt'].num_nodes
            assert x_dict['Comment'].size(0) == batched_data['Comment'].num_nodes
            assert x_dict['VarOcc'].size(0) == batched_data['VarOcc'].num_nodes

            # batch_dict 的最大索引要等于 batch 内图个数-1
            num_graphs = int(max(v.max() for v in batch_dict.values() if v.numel() > 0).item()) + 1
            assert labels.size(0) == num_graphs
            # logger.info(edge_index_dict)
            # 7) 返回你模型所需的原有接口
            return {
                'x_dict': x_dict,
                'mask_dict': mask_dict,
                'edge_index_dict': edge_index_dict,
                'batch_dict': batch_dict,
                'func': funcs,
                'choices': choices,
                'labels': labels
            }

        return collate_fn

def set_seed(seed=42):
    random.seed(seed)
    os.environ['PYHTONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True

from functools import partial
def train(args, train_dataset, model, accelerator):
    tokenizer = args.tokenizer
    collate_function = PyGGraphDataset.collate_fn_factory(tokenizer)
    # 关键修改：用partial绑定tokenizer到静态方法collate_fn
    # collate_function = partial(DGLGraphDataset.collate_fn, tokenizer=tokenizer)

    train_dataloader = DataLoader(
        train_dataset,
        shuffle=True,  # DDP时会自动处理sampler，直接用shuffle=True
        collate_fn=collate_function,
        batch_size=args.per_gpu_train_batch_size,
        num_workers=8,
        pin_memory=True
    )

    no_decay = ['bias', 'LayerNorm.weight']
    optimizer_grouped_parameters = [
        {'params': [p for n, p in model.named_parameters() if not any(nd in n for nd in no_decay)],
         'weight_decay': args.weight_decay},
        {'params': [p for n, p in model.named_parameters() if any(nd in n for nd in no_decay)], 'weight_decay': 0.0}
    ]
    optimizer = AdamW(optimizer_grouped_parameters, lr=args.learning_rate, eps=args.adam_epsilon)

    num_update_steps_per_epoch = len(train_dataloader) // args.gradient_accumulation_steps
    args.max_steps = args.epoch * num_update_steps_per_epoch

    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(args.max_steps * 0.1),
        num_training_steps=args.max_steps
    )

    # 【Accelerate 修改】使用accelerator.prepare准备所有组件
    model, optimizer, train_dataloader, scheduler = accelerator.prepare(
        model, optimizer, train_dataloader, scheduler
    )

    logger.info("***** Running training *****", main_process_only=True)
    logger.info(f"  Num examples = {len(train_dataset)}", main_process_only=True)
    logger.info(f"  Num Epochs = {args.epoch}", main_process_only=True)
    logger.info(f"  Instantaneous batch size per GPU = {args.per_gpu_train_batch_size}", main_process_only=True)
    logger.info(
        f"  Total train batch size (w. parallel, distributed & accumulation) = {args.per_gpu_train_batch_size * accelerator.num_processes * args.gradient_accumulation_steps}",
        main_process_only=True)
    logger.info(f"  Gradient Accumulation steps = {args.gradient_accumulation_steps}", main_process_only=True)
    logger.info(f"  Total optimization steps = {args.max_steps}", main_process_only=True)

    completed_steps = 0
    best_acc = 0.0

    for epoch in range(args.epoch):
        model.train()
        total_loss = 0
        progress_bar = tqdm(train_dataloader, desc=f"Epoch {epoch + 1}", disable=not accelerator.is_local_main_process)

        for step, batch in enumerate(progress_bar):
            # 前向传播，accelerator.autocast() 会自动处理混合精度
            with accelerator.autocast():
                loss, logits = model(batch)

            # 累积损失用于日志记录
            total_loss += loss.detach().float()

            # 【Accelerate 修改】反向传播
            # loss会自动根据梯度累积和分布式设置进行缩放
            accelerator.backward(loss)

            if (step + 1) % args.gradient_accumulation_steps == 0:
                # 【Accelerate 修改】梯度裁剪由accelerator处理
                if args.max_grad_norm > 0:
                    accelerator.clip_grad_norm_(model.parameters(), args.max_grad_norm)

                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                completed_steps += 1

            avg_loss = total_loss / (step + 1)
            progress_bar.set_postfix({"loss": f"{avg_loss:.4f}"})

        # 每个epoch结束后进行评估和保存
        if args.do_eval:
            results = evaluate(args, model, accelerator)
            logger.info(f"***** Epoch {epoch + 1} Evaluation results *****", main_process_only=True)
            for key, value in results.items():
                logger.info(f"  {key} = {value}", main_process_only=True)

            if results['eval_acc'] > best_acc:
                best_acc = results['eval_acc']
                logger.info(f"  New best accuracy: {best_acc:.4f}", main_process_only=True)

                # 【Accelerate 修改】保存模型
                accelerator.wait_for_everyone()
                unwrapped_model = accelerator.unwrap_model(model)
                output_dir = os.path.join(args.output_dir, 'checkpoint-best')
                accelerator.save_state(output_dir)  # 保存完整训练状态
                # 或者只保存模型
                # accelerator.save(unwrapped_model.state_dict(), os.path.join(output_dir, "pytorch_model.bin"))

        # 保存最后一个checkpoint
        accelerator.wait_for_everyone()
        output_dir = os.path.join(args.output_dir, 'checkpoint-last')
        accelerator.save_state(output_dir)


def evaluate(args, model, accelerator):
    eval_dataset = PyGGraphDataset(args, args.eval_data_file, accelerator)
    tokenizer = args.tokenizer
    collate_function = PyGGraphDataset.collate_fn_factory(tokenizer)
    # collate_function = partial(DGLGraphDataset.collate_fn, tokenizer=tokenizer)

    eval_dataloader = DataLoader(
        eval_dataset,
        shuffle=False,
        collate_fn=collate_function,
        batch_size=args.per_gpu_eval_batch_size,
        drop_last=False
    )

    # 【Accelerate 修改】准备评估数据加载器
    eval_dataloader = accelerator.prepare(eval_dataloader)

    logger.info("***** Running evaluation *****", main_process_only=True)
    logger.info(f"  Num examples = {len(eval_dataset)}", main_process_only=True)
    logger.info(f"  Batch size = {args.per_gpu_eval_batch_size}", main_process_only=True)

    model.eval()
    all_logits = []
    all_labels = []

    for batch in tqdm(eval_dataloader, desc="Evaluating", disable=not accelerator.is_local_main_process):
        with torch.no_grad():
            loss, logits = model(batch)

        # 【Accelerate 修改】收集所有GPU的结果
        logits = accelerator.gather_for_metrics(logits)
        labels = accelerator.gather_for_metrics(batch['labels'])

        all_logits.append(logits.cpu())
        all_labels.append(labels.cpu())

    all_logits = torch.cat(all_logits, 0)
    all_labels = torch.cat(all_labels, 0).cpu().numpy()
    prob = torch.sigmoid(all_logits).cpu().numpy()  # [总样本数]
    preds = prob > 0.5

    eval_acc = np.mean(all_labels == preds)
    f1 = f1_score(all_labels, preds)
    precision = precision_score(all_labels, preds)
    recall = recall_score(all_labels, preds)

    result = {"eval_acc": eval_acc, "f1_score": f1, "precision": precision, "recall": recall}
    return result


def test(args, model, tokenizer=None):
    print()
    # # Loop to handle MNLI double evaluation (matched, mis-matched)
    # eval_dataset = DGLGraphDataset(args, args.test_data_file, graph_processor=args.graph_processor)
    #
    # args.eval_batch_size = args.per_gpu_eval_batch_size * max(1, args.n_gpu)
    # # Note that DistributedSampler samples randomly
    # eval_sampler = SequentialSampler(eval_dataset) if args.local_rank == -1 else DistributedSampler(eval_dataset)
    # eval_dataloader = DataLoader(eval_dataset,
    #                              collate_fn=DGLGraphDataset.collate_fn,
    #                              sampler=eval_sampler, batch_size=args.eval_batch_size,num_workers=8,pin_memory=True)
    #
    # # multi-gpu evaluate
    # if args.n_gpu > 1:
    #     model = torch.nn.DataParallel(model)
    #
    # # Eval!
    # logger.info("***** Running Test *****")
    # logger.info("  Num examples = %d", len(eval_dataset))
    # logger.info("  Batch size = %d", args.eval_batch_size)
    #
    # model.eval()
    # logits = []
    # all_labels = []
    #
    # for batch in tqdm(eval_dataloader, total=len(eval_dataloader)):
    #     batched_g, stmt_texts, var_texts, batch_labels = batch
    #     batched_g = batched_g.to(args.device)
    #
    #     batch_labels = batch_labels.to(args.device)
    #
    #     with torch.no_grad():
    #         if args.fp16:
    #             with autocast():
    #                 lm_loss, logit = model(batched_g, stmt_texts, var_texts, batch_labels)
    #         else:
    #             lm_loss, logit = model(batched_g, stmt_texts, var_texts, batch_labels)
    #
    #         logits.append(logit.cpu().numpy())
    #         all_labels.append(batch_labels.cpu().numpy())
    #
    # logits = np.concatenate(logits, 0)
    # all_labels = np.concatenate(all_labels, 0)
    # preds = logits[:, 0] > 0.5
    # eval_acc = np.mean(all_labels == preds)
    # if "unlabel_train" in args.eval_data_file:
    #     np.save("./vulnerability_prediction/preds_unlabel_train_gcb", logits)
    # # print(logits)
    # # labels = np.concatenate(labels, 0)
    # # preds = logits[:, 0] > 0.5
    # # eval_acc = np.mean(labels == preds)
    # print(eval_acc)
    # # with open(os.path.join(args.output_dir,"predictions.txt"),'w') as f:
    # #     for example,pred in zip(eval_dataset.examples,preds):
    # #         if pred:
    # #             f.write(example.idx+'\t1\n')
    # #         else:
    # #             f.write(example.idx+'\t0\n')
    # # 计算并打印评估指标
    # f1 = f1_score(all_labels, preds)
    # precision = precision_score(all_labels, preds)
    # recall = recall_score(all_labels, preds)
    #
    # logger.info(f"Test Accuracy: {eval_acc:.4f}")
    # logger.info(f"Test F1 Score: {f1:.4f}")
    # logger.info(f"Test Precision: {precision:.4f}")
    # logger.info(f"Test Recall: {recall:.4f}")
    #
    #  # 保存预测结果到文件
    # with open(os.path.join(args.output_dir, "predictions.txt"), 'w') as f:
    #     for i, (pred, label) in enumerate(zip(preds, all_labels)):
    #         f.write(f"{i}\t{int(pred)}\t{int(label)}\n")

def main():
    parser = argparse.ArgumentParser()

    ## Required parameters
    parser.add_argument("--train_data_file", default=None, type=str, required=True,
                        help="The input training data file (a text file).")
    parser.add_argument("--output_dir", default="../", type=str, required=True,
                        help="The output directory where the model predictions and checkpoints will be written.")

    ## Other parameters
    parser.add_argument("--eval_data_file", default=None, type=str,
                        help="An optional input evaluation data file to evaluate the perplexity on (a text file).")
    parser.add_argument("--test_data_file", default=None, type=str,
                        help="An optional input evaluation data file to evaluate the perplexity on (a text file).")

    parser.add_argument("--codebert_path", default="/rhome/baotie/hyy/codebert/codebert-base", type=str,
                        help="CodeBERT模型路径（用于节点特征编码）")

    parser.add_argument("--hidden_dim", default=256, type=int,
                        help="HGT隐藏层维度")
    parser.add_argument("--out_dim", default=128, type=int,
                        help="模型输出层维度（对应分类头的中间维度）")
    parser.add_argument("--num_heads", default=4, type=int,
                        help="HGT注意力头数")
    parser.add_argument("--num_layers", default=2, type=int,
                        help="HGT层数")

    parser.add_argument("--train_batch_size", default=4, type=int,
                        help="Batch size per GPU/CPU for training.")
    parser.add_argument("--eval_batch_size", default=4, type=int,
                        help="Batch size per GPU/CPU for evaluation.")
    parser.add_argument("--learning_rate", default=5e-5, type=float,
                        help="The initial learning rate for Adam.")
    parser.add_argument("--weight_decay", default=0.0, type=float,
                        help="Weight deay if we apply some.")
    parser.add_argument("--max_grad_norm", default=1.0, type=float,
                        help="Max gradient norm.")
    parser.add_argument("--num_train_epochs", default=1.0, type=float,
                        help="Total number of training epochs to perform.")
    parser.add_argument('--seed', type=int, default=42,
                        help="random seed for initialization")
    parser.add_argument('--epoch', type=int, default=42,
                        help="random seed for initialization")
    parser.add_argument('--gradient_accumulation_steps', type=int, default=1,
                        help="Number of updates steps to accumulate before performing a backward/update pass.")
    parser.add_argument("--adam_epsilon", default=1e-8, type=float,
                        help="Epsilon for Adam optimizer.")
    parser.add_argument("--do_train", action='store_true',
                        help="Whether to run training.")
    parser.add_argument("--do_eval", action='store_true',
                        help="Whether to run eval on the dev set.")
    parser.add_argument("--do_test", action='store_true',
                        help="Whether to run eval on the dev set.")
    parser.add_argument("--evaluate_during_training", action='store_true',
                        help="Run evaluation during training at each logging step.")



    parser.add_argument("--model_type", default="bert", type=str,
                        help="The model architecture to be fine-tuned.")
    parser.add_argument("--model_name_or_path", default=None, type=str,
                        help="The model checkpoint for weights initialization.")


    parser.add_argument("--mlm", action='store_true',
                        help="Train with masked-language modeling loss instead of language modeling.")
    parser.add_argument("--mlm_probability", type=float, default=0.15,
                        help="Ratio of tokens to mask for masked language modeling loss")


    parser.add_argument("--config_name", default="", type=str,
                        help="Optional pretrained config name or path if not the same as model_name_or_path")
    parser.add_argument("--tokenizer_name", default="", type=str,
                        help="Optional pretrained tokenizer name or path if not the same as model_name_or_path")
    parser.add_argument("--cache_dir", default="", type=str,
                        help="Optional directory to store the pre-trained models downloaded from s3 (instread of the default one)")
    # parser.add_argument("--code_length", default=256, type=int,
    #                     help="Optional Code input sequence length after tokenization.")
    parser.add_argument("--data_flow_length", default=64, type=int,
                        help="Optional Data Flow input sequence length after tokenization.")

    parser.add_argument("--do_lower_case", action='store_true',
                        help="Set this flag if you are using an uncased model.")
    parser.add_argument("--no_cuda", action='store_true',
                        help="Avoid using CUDA when available")



    parser.add_argument("--max_steps", default=-1, type=int,
                        help="If > 0: set total number of training steps to perform. Override num_train_epochs.")
    parser.add_argument("--warmup_steps", default=0, type=int,
                        help="Linear warmup over warmup_steps.")

    parser.add_argument('--logging_steps', type=int, default=50,
                        help="Log every X updates steps.")
    parser.add_argument('--save_steps', type=int, default=50,
                        help="Save checkpoint every X updates steps.")
    parser.add_argument('--save_total_limit', type=int, default=None,
                        help='Limit the total amount of checkpoints, delete the older checkpoints in the output_dir, does not delete by default')
    parser.add_argument("--eval_all_checkpoints", action='store_true',
                        help="Evaluate all checkpoints starting with the same prefix as model_name_or_path ending and ending with step number")

    parser.add_argument('--overwrite_output_dir', action='store_true',
                        help="Overwrite the content of the output directory")
    parser.add_argument('--overwrite_cache', action='store_true',
                        help="Overwrite the cached training and evaluation sets")

    parser.add_argument('--fp16', action='store_true',
                        help="Whether to use 16-bit (mixed) precision (through NVIDIA apex) instead of 32-bit")
    parser.add_argument('--fp16_opt_level', type=str, default='O1',
                        help="For fp16: Apex AMP optimization level selected in ['O0', 'O1', 'O2', and 'O3']."
                             "See details at https://nvidia.github.io/apex/amp.html")
    parser.add_argument("--local_rank", type=int, default=-1,
                        help="For distributed training: local_rank")
    parser.add_argument('--server_ip', type=str, default='', help="For distant debugging.")
    parser.add_argument('--server_port', type=str, default='', help="For distant debugging.")
    # 【Accelerate 修改】用 per_gpu_... 代替 train_batch_size
    parser.add_argument("--per_gpu_train_batch_size", default=4, type=int, help="Batch size per GPU for training.")
    parser.add_argument("--per_gpu_eval_batch_size", default=4, type=int, help="Batch size per GPU for evaluation.")
    # 删除了train_batch_size和eval_batch_size

    args = parser.parse_args()

    # 【Accelerate 修改】初始化 Accelerator
    # DeepSpeed需要find_unused_parameters=False
    ddp_kwargs = DistributedDataParallelKwargs(find_unused_parameters=True)
    accelerator = Accelerator(kwargs_handlers=[ddp_kwargs])

    # # Setup distant debugging if needed
    # if args.server_ip and args.server_port:
    #     # Distant debugging - see https://code.visualstudio.com/docs/python/debugging#_attach-to-a-local-script
    #     import ptvsd
    #     print("Waiting for debugger attach")
    #     ptvsd.enable_attach(address=(args.server_ip, args.server_port), redirect_output=True)
    #     ptvsd.wait_for_attach()

    # 【修改】删除 logging.basicConfig，并用 accelerate 的方式设置日志级别
    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
        level=logging.INFO,
    )
    logger.info(accelerator.state, main_process_only=False)
    # 【Accelerate 修改】设置种子
    if args.seed is not None:
        set_seed(args.seed)

    # 【Accelerate 修改】主进程创建输出目录
    if accelerator.is_main_process:
        if args.output_dir is not None:
            os.makedirs(args.output_dir, exist_ok=True)
    accelerator.wait_for_everyone()

    # 定义边类型（需与模型和数据一致）
    edge_types = [
        ('Stmt', 'cfg', 'Stmt'),
        # ('VarOcc', 'attachesTo', 'Stmt'),
        # ('VarOcc', 'dfg', 'VarOcc')
        ('Comment', 'comments_on', 'Stmt')
    ]


    # Load pretrained model and tokenizer
    # if args.local_rank not in [-1, 0]:

    #     torch.distributed.barrier()  # Barrier to make sure only the first process in distributed training download model & vocab

    model = UnifiedPyGModel(
        codebert_path=args.codebert_path,
        hidden_dim=args.hidden_dim,
        out_dim=args.out_dim,
        num_layers=args.num_layers
    )
    args.tokenizer = model.tokenizer


    # model = model.to(args.device)
    # 2. 你的 graph_processor 现在只用于在 Dataset 中构建图
    # 它内部的 text_encoder 已经被 UnifiedDGLModel 替代了
    # 所以传递一个简化版的 processor，或者 Dataset 内部也可以直接用

    args.max_nodes_in_graph=500

    # Training

    if args.do_train:
        # 数据集加载也需要在所有进程中进行，以便DDP知道总大小
        train_dataset = PyGGraphDataset(args, args.train_data_file, accelerator)
        train(args, train_dataset, model, accelerator)

    results = {}
    # 【Accelerate 修改】评估和测试只在主进程中触发
    if args.do_eval and accelerator.is_main_process:
        logger.info("***** Final evaluation on dev set *****")
        # accelerator.load_state()可以加载最好的checkpoint
        # 这里简化为直接用训练结束的模型评估
        results = evaluate(args, model, accelerator)
        logger.info("***** Eval results *****")
        for key, value in results.items():
            logger.info(f"  {key} = {value:.4f}")

    if args.do_test and accelerator.is_main_process:
        logger.info("***** Final evaluation on dev set *****")
        # accelerator.load_state()可以加载最好的checkpoint
        # 这里简化为直接用训练结束的模型评估
        test(args, model, accelerator)
        logger.info("***** Eval results *****")
        # for key, value in results.items():
        #     logger.info(f"  {key} = {value:.4f}")

    return results


if __name__ == "__main__":
    main()