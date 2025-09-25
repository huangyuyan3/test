import json
import torch  # PyG迁移修改：导入torch用于保存HeteroData
import os
from jsonlines import jsonlines
from tqdm import tqdm
from transformers import RobertaTokenizer
import logging
from hacg_pipeline_dgl import GraphBuilder, DFG_c, tree_to_token_index, index_to_code_token, prepare_c_source
from parser.parser_folder.utils import remove_comments_and_docstrings

# 配置日志（原有逻辑完全不变）
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def main():
    # 1. 配置参数（原有逻辑完全不变）
    args = {
        "codebert_path": "/rhome/baotie/hyy/codebert/codebert-base",
        "raw_data_path": "/rhome/baotie/hyy/scale_new/SCT-Enhanced/data/Reveal/test_cdata_results_dsV2without_here_matchV3.jsonl",
        "preprocessed_data_path": "/rhome/baotie/hyy/scale_new/SCT-Enhanced/data/Reveal/hg/preprocessed_test_cdc_pyG_cfgco16.jsonl",
        "max_nodes_in_graph": 500,
        "max_stmt_len": 512,
        "max_comment_len": 32,
        "max_var_len": 16,
        "graph_save_dir": "/rhome/baotie/hyy/scale_new/SCT-Enhanced/data/Reveal/hg/test_graph_binaries_cdc_pyG_cfgco16"
    }

    # 创建图保存目录（原有逻辑完全不变）
    os.makedirs(args["graph_save_dir"], exist_ok=True)

    # 2. 初始化Tokenizer（原有逻辑完全不变）
    tokenizer = RobertaTokenizer.from_pretrained(args["codebert_path"])
    special_tokens = {"additional_special_tokens": ["[VAR]", "[ROLE]"]}
    tokenizer.add_special_tokens(special_tokens)

    # 3. 加载原始数据并预处理（核心逻辑不变，仅修改图相关部分）
    skipped_samples_log = []
    skipped_count = 0

    with open(args["raw_data_path"], 'r', encoding='utf-8') as raw_f:
        for line in tqdm(raw_f, desc="Preprocessing Raw Data"):
            try:
                # 解析原始JSON（原有逻辑完全不变）
                js = json.loads(line)
                idx = js.get("idx")
                if idx is None:
                    idx = f"unknown_{len(skipped_samples_log) + (len(jsonlines.open(args['preprocessed_data_path']).read()) if os.path.exists(args['preprocessed_data_path']) else 0)}"
            except json.JSONDecodeError as e:
                logger.warning(f"Sample JSON decode error: {str(e)}, skipping")
                continue

            try:
                # 4. 构建图：PyG迁移修改→调用build_pyg_graph（替代build_dgl_graph）
                code = js['choices']
                print(js['idx'])
                code_str, code = prepare_c_source(code)

                gb = GraphBuilder(
                    code=code_str,
                    your_dfg_c_fn=DFG_c,
                    your_tree_to_token_index_fn=tree_to_token_index,
                    your_index_to_code_token_fn=index_to_code_token
                )
                # PyG迁移修改：接收HeteroData（替代DGL图g）
                pyg_data, meta, pg_for_encoding = gb.build_pyg_graph()

                # 5. 过滤无效/超大样本（原有逻辑完全不变）
                if meta['num_stmts'] == 0:
                    logger.warning(f"Skipping sample {idx} because meta['num_stmts']==0")
                    skipped_samples_log.append(js)
                    skipped_count += 1
                    continue
                if meta['num_comments'] == 0:
                    logger.warning(f"Skipping sample {idx} because meta['num_comments']==0")
                    skipped_samples_log.append(js)
                    skipped_count += 1
                    continue
                if meta['num_varoccs'] == 0:
                    logger.warning(f"Skipping sample {idx} because meta['num_varoccs']==0")
                    skipped_samples_log.append(js)
                    skipped_count += 1
                    continue
                total_nodes = meta['num_stmts'] + meta['num_comments']+meta['num_varoccs']
                if total_nodes > args["max_nodes_in_graph"]:
                    logger.warning(f"Skipping sample {idx} (nodes: {total_nodes} > {args['max_nodes_in_graph']})")
                    skipped_samples_log.append(js)
                    skipped_count += 1
                    continue

                # 6. 提取Stmt/Var/Comment文本并Tokenize（原有逻辑完全不变）
                stmt_dict = meta['stmts']
                stmt_texts = [stmt_dict[sid].text for sid in sorted(stmt_dict.keys())]
                stmt_tokens = tokenizer(stmt_texts, truncation=True, max_length=args["max_stmt_len"], padding=False)
                stmt_attention_masks = stmt_tokens["attention_mask"]

                comment_dict = meta['comments']
                comment_texts = [comment_dict[sid].content for sid in sorted(comment_dict.keys())]
                comment_tokens = tokenizer(comment_texts, truncation=True, max_length=args["max_comment_len"], padding=False)
                comment_attention_masks = comment_tokens["attention_mask"]

                var_dict = meta['varoccs']
                var_texts=[]
                for vid in sorted(var_dict.keys()):
                    var_occ = var_dict[vid]
                    var_text = f"[VAR] {var_occ.name} [ROLE] {var_occ.kind}"
                    var_texts.append(var_text)
                var_tokens = tokenizer(var_texts, truncation=True, max_length=args["max_var_len"], padding=False)
                var_attention_masks = var_tokens["attention_mask"]

                # 7. PyG迁移修改：保存HeteroData（替代dgl.save_graphs）
                graph_filename = f"graph_sample_{idx}.pt"  # 后缀改为.pt（PyTorch序列化格式）
                graph_save_path = os.path.join(args["graph_save_dir"], graph_filename)
                torch.save(pyg_data, graph_save_path)  # 保存PyG图

                # 8. 构造预处理样本字典（原有逻辑完全不变，仅graph_path指向PyG图文件）
                preprocessed_sample = {
                    "idx": idx,
                    "graph_path": graph_save_path,  # 路径格式不变，仅文件内容是PyG图
                    "stmt_input_ids": stmt_tokens["input_ids"],
                    "stmt_attention_masks": stmt_attention_masks,
                    "var_input_ids":var_tokens["input_ids"],
                    "var_attention_masks":var_attention_masks,
                    "comment_input_ids": comment_tokens["input_ids"],
                    "comment_attention_masks": comment_attention_masks,
                    "target": js['target'],
                    "func": js['func'],
                    "clean_code": js['clean_code'],
                    "choices":js['choices'],
                    "meta": {
                        "num_stmts": meta["num_stmts"],
                        "num_comments": meta["num_comments"],
                        "num_varoccs": meta["num_varoccs"],
                        "total_nodes": total_nodes,
                        "comment_id_map":meta["comment_id_map"],
                    }
                }

                # 9. 写入预处理数据（原有逻辑完全不变）
                with jsonlines.open(args["preprocessed_data_path"], mode='a') as f:
                    f.write(preprocessed_sample)

            except Exception as e:
                logger.warning(f"Failed to process sample {idx}: {str(e)}", exc_info=True)
                skipped_samples_log.append(js)
                continue

    # 10. 保存跳过样本日志（原有逻辑完全不变）
    with open("skipped_samples_preprocess.jsonl", "w", encoding="utf-8") as f_skip:
        for item in skipped_samples_log:
            f_skip.write(json.dumps(item, ensure_ascii=False) + "\n")

    logger.info(
        f"Preprocessing done! Total skipped: {skipped_count}, Valid samples saved to {args['preprocessed_data_path']}")


if __name__ == "__main__":
    main()