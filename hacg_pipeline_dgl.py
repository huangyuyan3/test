# -*- coding: utf-8 -*-

import os
import tree_sitter_c as tsc
from dataclasses import dataclass
from parser.parser_folder import (remove_comments_and_docstrings,
                           tree_to_token_index,
                           index_to_code_token,)
from typing import List, Dict, Tuple, Optional, Any
from parser.parser_folder.DFG_c import DFG_c
# === 解析相关 ===
from torch_geometric.data import HeteroData
import dgl
from dgl.nn.pytorch import HeteroGraphConv, SAGEConv
from parser.parser_folder import utils
# === 深度学习 / 图 ===
import torch
from tree_sitter import Language, Parser

# --------------------------
# 1) 语法树与工具
# --------------------------
# LangC = get_language("c")
# _TS_PARSER_C = Parser()
# _TS_PARSER_C.set_language(LangC)
parsers = {}
dfg_function = {
    # 'python': DFG_python,
    # 'java': DFG_java,
    'c': DFG_c,
}

for lang in dfg_function:
    LANGUAGE = Language(tsc.language())
    parser = Parser(LANGUAGE)
    # parser.set_language(LANGUAGE) # 为解析器绑定对应语言
    # 存储“解析器+DFG提取函数”的映射（后续按语言调用）
    parser = [parser, dfg_function[lang]]
    parsers[lang] = parser


STMT_TYPES = {
    'declaration',
    'expression_statement',
    'return_statement',
    'if_statement',
    'while_statement', 'for_statement', 'do_statement',
    'switch_statement',"goto_statement",
    'break_statement', 'continue_statement',
    'case_statement', 'default_label', 'labeled_statement','function_definition'
#     "compound_statement",  # 代码块 { ... }也当作“语句”节点来承接子语句（可选）
}

# 根据 AST 节点的位置信息（行、列），从代码行列表中提取该节点对应的原始文本。
def node_text(code_lines: List[str], node) -> str:
    (rs, cs) = node.start_point
    (re, ce) = node.end_point
    if rs == re:
        return code_lines[rs][cs:ce]
    parts = [code_lines[rs][cs:]] + code_lines[rs+1:re] + [code_lines[re][:ce]]
    return "\n".join(parts)


# 深度优先搜索（DFS）遍历 AST 节点，生成节点迭代器。
def walk(node):
    """DFS 遍历节点"""
    stack = [node]
    while stack:
        n = stack.pop()
        yield n
        # 逆序压栈保持前序
        for c in reversed(n.children):
            stack.append(c)

def is_stmt(node) -> bool:
    return node.type in STMT_TYPES



# sid：语句唯一 ID；
# type：语句类型；
# start_point/end_point：语句在代码中的位置；
# text：语句的原始文本；
# parent_sid：记录外层代码块（compound_statement）的sid，用于构建层级关系。
@dataclass
class Stmt:
    sid: int
    type: str
    start_point: Tuple[int, int]
    end_point: Tuple[int, int]
    text: str
    parent_sid: Optional[int] = None  # 可选：挂接到外层 compound


class Comment:
    """存储单个注释的核心信息，用于与CFG节点关联"""
    def __init__(self, cid: int, content: str, line_num: int):
        self.cid = cid          # 注释唯一ID
        self.content = content  # 注释内容（去除//和前后空格）
        self.line_num = line_num# 注释所在的代码行号

    def __str__(self):
        return f"Comment{self.cid} (行{self.line_num}): {self.content}"
class CFGBuilder:
    """封装语句级控制流图（CFG）的构建逻辑，从代码中提取语句节点和控制流边。

    - 顺序 next
    - if 真/假 true/false
    - while/for 回边 back 到条件
    - do-while 回边 back 到条件
    """
    def __init__(self, code: str):
        self.code = code

        self.lines = code.splitlines()
        parser = parsers['c']
        self.tree = parser[0].parse(bytes(code, 'utf8'))
        self.root = self.tree.root_node
        self.stmts: List[Stmt] = []  # 存储所有语句节点
        self.sid_of_node: Dict[Any, int] = {} # AST节点→sid的映射
        self.edges_cfg: Dict[str, List[Tuple[int, int]]] = { # CFG边集合（按类型分类）
            "cfg_next": [], # 顺序执行边（语句A→语句B，A执行完后执行B）
            "cfg_true": [],   # if/循环条件为真的分支边（条件语句→真分支语句）
            "cfg_false": [],   # if条件为假的分支边（条件语句→假分支语句）
            "cfg_back": [],  # 循环回边（循环体末尾→循环条件语句）
            "cfg_case": [],  # switch语句的case分支
        }

        self.comments: List[Comment] = []  # 所有提取的注释列表
        self.comment_line_map: Dict[int, int] = {}  # 代码行号→注释ID
        self.comment_to_cfg: Dict[int, List[int]] = {}  # 注释ID→关联的CFG节点SID列表
        self.cfg_to_comment: Dict[int, List[int]] = {}  # CFG节点SID→关联的注释ID列表

        self._extract_comments()


    def build(self):
        self._collect_statements()  # 收集CFG节点
        self._build_recursive(self.root, break_target=None, continue_target=None)  # 构建CFG边
        self._link_comment_to_cfg()  # 建立注释与CFG节点的关联

        return self.stmts, self.edges_cfg, self.comments, self.comment_to_cfg, self.cfg_to_comment


    def _extract_comments(self):

        cid = 0
        for line_num, line in enumerate(self.lines):
            line_stripped = line.strip()
            # 筛选有效注释：包含//、 /* ... */、非字符串内、非空
            # 包含/*且包含*/，且不在字符串内
            if '/*' in line_stripped and '*/' in line_stripped and not line_stripped.startswith(('"', "'")):
                # 提取 /* 和 */ 之间的内容
                # 先找/*的位置，从其后开始截取；再找*/的位置，截取到其前
                comment_part = line_stripped.split('/*', 1)[1].split('*/', 1)[0].strip()
                if comment_part:  # 过滤空注释（如/**/）
                    comment = Comment(cid=cid, content=comment_part, line_num=line_num)
                    self.comments.append(comment)
                    self.comment_line_map[line_num] = cid
                    self.comment_to_cfg[cid] = []
                    cid += 1
                    # 处理完/*注释后，清空line_stripped避免重复提取（如同一行同时有/*和//）
                    line_stripped = line_stripped.split('*/', 1)[1].strip()
                    if not line_stripped:
                        continue

            if '//' in line_stripped and not line_stripped.startswith(('"', "'")):
                # 提取//后的注释内容
                comment_content = line_stripped.split('//', 1)[1].strip()
                if comment_content:  # 过滤空注释
                    comment = Comment(cid=cid, content=comment_content, line_num=line_num)
                    self.comments.append(comment)
                    self.comment_line_map[line_num] = cid  # 行号绑定CID
                    self.comment_to_cfg[cid] = []  # 初始化注释→CFG映射
                    cid += 1

    def _link_comment_to_cfg(self):
        """
        1. 遍历每个CFG节点，获取其起始行号
        2. 按规则匹配对应的注释，更新双向映射
        """
        for stmt in self.stmts:
            stmt_sid = stmt.sid
            stmt_line = stmt.start_point[0]  # CFG节点的起始代码行号
            matched_cids = []  # 当前CFG节点匹配的注释ID

            # 规则1：注释在代码行上方（注释行号 = 代码行号 - 1）
            comment_line_above = stmt_line - 1
            if comment_line_above in self.comment_line_map:
                matched_cids.append(self.comment_line_map[comment_line_above])

            # 规则2：注释在代码行末尾（注释行号 = 代码行号）
            if stmt_line in self.comment_line_map:
                matched_cids.append(self.comment_line_map[stmt_line])

            # 去重（避免同一注释被重复匹配）
            matched_cids = list(set(matched_cids))

            # 更新双向映射
            for cid in matched_cids:
                self.comment_to_cfg[cid].append(stmt_sid)  # 注释→CFG节点
                if stmt_sid not in self.cfg_to_comment:
                    self.cfg_to_comment[stmt_sid] = []
                self.cfg_to_comment[stmt_sid].append(cid)  # CFG节点→注释

    # 遍历 AST，收集所有 “语句级节点”，生成Stmt对象并存储。
    # 通过walk遍历 AST 所有节点，用is_stmt筛选语句节点，调用node_text提取节点文本，
    # 最终将Stmt加入self.stmts，并建立AST节点→sid的快速查询映射。

    def _collect_statements(self):
        # print("--- 开始诊断AST节点 ---")
        node_count = 0
        error_found = False

        sid = 0

        # 收集语句级节点
        for n in walk(self.root):
            code = node_text(self.lines, n)
            code = remove_comments_and_docstrings(code, 'c')
            if is_stmt(n):
                s = Stmt(
                    sid=sid,
                    type=n.type,
                    start_point=n.start_point,
                    end_point=n.end_point,
                    text=code,
                )
                # 按 语句出现顺序 自增分配 sid（从 0 开始）
                self.sid_of_node[n] = sid
                self.stmts.append(s)
                sid += 1

    # 找某 AST 节点子树中第一个语句的sid（如 if 条件子树中的第一个语句）；
    def _first_stmt_sid_in(self, node) -> Optional[int]:
        if node in self.sid_of_node:
            return self.sid_of_node[node]
        # 找到 node 子树中的第一个语句 sid
        for n in walk(node):
            if n in self.sid_of_node:
                return self.sid_of_node[n]
        return None

    # 找某 AST 节点子树中最后一个语句的sid（如循环体的最后一个语句）；
    def _last_stmt_sid_in(self, node) -> Optional[int]:
        last = None
        if node in self.sid_of_node:
            last = self.sid_of_node[node]
        for n in walk(node):
            if n in self.sid_of_node:
                last = self.sid_of_node[n]
        return last

    # 找某节点（或其子树）之后下一个语句的sid（用于构建顺序执行边）。
    def _next_stmt_sid_after(self, node) -> Optional[int]:
        node_end = node.end_point
        next_s = None
        # 寻找物理位置上紧随 node 之后的第一个语句
        for s in self.stmts:
            if s.start_point >= node_end:
                if next_s is None or s.start_point < next_s.start_point:
                    next_s = s
        return next_s.sid if next_s else None




    """
    node：当前要处理的 AST 节点（如 if_statement、expression_statement）；
    break_target：break 语句的跳转目标 sid（由外层循环传递，如 while 循环后语句的 sid）；
    continue_target：continue 语句的跳转目标 sid（由外层循环传递，如 while 循环头的 sid）；
    返回值：元组 (entry_sid, exit_sids)，分别表示「当前节点对应子 CFG 的入口 sid」和「子 CFG 的所有出口 sid 列表」。
    """
    def _build_recursive(self, node, break_target, continue_target, next_sibling_entry=None) -> Tuple[Optional[int], List[int]]:

        """
        :param node: 当前AST节点。
        :param break_target: break语句的目标sid。
        :param continue_target: continue语句的目标sid。
        :return: (entry_sid, exit_sids)，即此节点对应CFG子图的入口和出口sid列表。
        """
        if node is None:
            return None, []

        if node.type == 'function_definition':
            func_sid = self.sid_of_node.get(node)
            body_node = node.child_by_field_name('body')

            if not body_node:
                return func_sid, []

            body_entry_sid, body_exit_sids = self._build_recursive(body_node, break_target, continue_target,next_sibling_entry)

            if func_sid is not None and body_entry_sid is not None:
                # print("cfgnext------->",(func_sid, body_entry_sid))
                self.edges_cfg['cfg_next'].append((func_sid, body_entry_sid))

            return func_sid, body_exit_sids
        # --- END OF NEW BLOCK ---

        if node.type == 'compound_statement':
            # print("--------------compound_statement")
            # 代码块子 CFG 的入口 sid（初始为 None，后续赋值为第一个子语句的入口）；
            entry = None
            # 代码块子 CFG 的出口 sid 列表（初始为空，后续赋值为最后一个子语句的出口）。
            exits = []
            prev_exits = []
            # 记录「前一个子语句的出口列表」，用于连接当前子语句的入口（实现顺序跳转），初始为 None。
            # 预先找出所有语句子节点
            stmt_children = [child for child in node.children if is_stmt(child)]

            for i, child in enumerate(stmt_children):
                # 找出下一个语句子节点的入口 SID
                next_entry_for_child = None
                if i + 1 < len(stmt_children):
                    # print("next_node",self._next_stmt_sid_after(child))
                    next_entry_for_child = self._next_stmt_sid_after(child)

                # 递归处理当前子语句：调用 _build_recursive 获取子语句的「入口 child_entry」和「出口列表 child_exits」；
                # 传递 break_target 和 continue_target：确保代码块内的 break/continue 能拿到外层上下文的跳转目标。
                child_entry, child_exits = self._build_recursive(child, break_target, continue_target,next_entry_for_child)

                # 若 entry 为 None（说明是第一个有效子语句），
                # 则将代码块的入口 entry 赋值为第一个子语句的入口 child_entry；
                if child_entry is not None:
                    if entry is None:
                        entry = child_entry  # 整个代码块的入口是第一个子语句的入口


                    # 将前一个语句的出口连接到当前语句的入口
                    # 若 prev_exits 不为空（说明存在前一个有效子语句），则为前一个子语句的每个出口，
                    # 添加一条到当前子语句入口的 cfg_next 边；
                    if prev_exits:
                        for prev_exit in prev_exits:
                            # print("cfgnext------->", (prev_exit, child_entry))
                            self.edges_cfg['cfg_next'].append((prev_exit, child_entry))

                # 将「前一个子语句的出口列表」更新为当前子语句的出口列表，为下一次循环（处理下一个子语句）做准备。
                prev_exits = child_exits  # 更新“前一个出口”

            # 整个代码块的出口就是最后一个语句的出口
            # 确定代码块的出口：代码块的出口是「最后一个子语句的出口列表」（若没有子语句，出口为空列表）
            # print(f"--- Exiting compound_statement, entry={entry}, exits={prev_exits} ---")
            exits = prev_exits if prev_exits is not None else []
            return entry, exits

        # ----------------- 控制流结构 -----------------
        if node.type == 'if_statement':
            # print("--------------------if_statement")
            if_sid = self.sid_of_node[node] #作为 if 子 CFG 的入口
            # if 子 CFG 的出口列表（初始为空，后续合并 then 和 else 分支的出口）。
            exits = []

            # then 分支
            # 获取 if 的真分支节点（then 块，即 if 条件为真时执行的代码）
            then_node = node.child_by_field_name('consequence')
            # 递归处理 then 分支：获取 then 分支的入口 then_entry 和出口列表 then_exits。
            then_entry, then_exits = self._build_recursive(then_node, break_target, continue_target,next_sibling_entry)

            # 添加 if 真分支的控制流边：若 then 分支有入口，
            # 则在 cfg_true（条件为真的跳转）中添加 (if_sid, then_entry) 边
            if then_entry:
                # print("cfgtreu---->",(if_sid, then_entry))
                self.edges_cfg['cfg_true'].append((if_sid, then_entry))

            # 将 then 分支的出口列表合并到 if 的出口列表中（if 执行完 then 分支后，出口就是 then 分支的出口）
            exits.extend(then_exits)
            alt = node.child_by_field_name('alternative')
            # else 分支
            else_node = node.child_by_field_name('alternative')
            if alt:
                # 如果是 else_clause，取里面真正的语句节点
                else_node = alt
                # print("++++++++++++++",else_node)
                if alt.type == 'else_clause':
                    # 取第一个是语句的子节点
                    else_node = alt.named_children[0]
                elif is_stmt(alt):
                    # 如果 alternative 本身就是个语句
                    else_node = alt
            # print("--------------------------------", else_node)
            if else_node:
                else_entry, else_exits = self._build_recursive(else_node, break_target, continue_target,next_sibling_entry)
                # 添加 if 假分支的控制流边：若 else 分支有入口，则在 cfg_false（条件为假的跳转）
                # 中添加 (if_sid, else_entry) 边，表示 if 条件为假时跳转到 else 分支入口
                if else_entry:
                    # print('cfg_false---->',(if_sid, else_entry))
                    self.edges_cfg['cfg_false'].append((if_sid, else_entry))
                exits.extend(else_exits)
            else:
                # 没有 else 分支，则 false 边直接连接到下一个兄弟节点
                if next_sibling_entry is not None:
                    # print('cfg_false---->',(if_sid, next_sibling_entry))
                    self.edges_cfg['cfg_false'].append((if_sid, next_sibling_entry))
                # 如果没有else，if自身的false出口就是其一
                # 若不存在 else 分支：if 条件为假时，直接跳过 if 语句执行后续代码，
                # 因此将 if 自身的 sid 作为假分支的出口（后续父节点会连接 if_sid 到下一条语句）。
                exits.append(if_sid)

            return if_sid, exits

        if node.type in {'while_statement', 'for_statement'}:
            # print("-----------------while_statement")
            loop_sid = self.sid_of_node[node]
            # 更新上下文：break的目标是循环之后，continue的目标是循环自身
            # break 执行后跳转到「循环之后的第一个语句 sid」
            new_break_target = self._next_stmt_sid_after(node)
            # continue 执行后跳回「循环头（循环条件判断点）」，即 loop_sid。
            new_continue_target = loop_sid

            # body_node：循环体节点（如 while 后的 {a++;}）
            body_node = node.child_by_field_name('body')
            # 递归处理循环体，传递更新后的 new_break_target 和 new_continue_target
            # （确保循环体内的 break/continue 能跳转到正确目标），
            # 获取循环体的入口 body_entry 和出口列表 body_exits。
            body_entry, body_exits = self._build_recursive(body_node, new_break_target, new_continue_target,next_sibling_entry)

            # 若循环体有入口，则在 cfg_true 中添加 (loop_sid, body_entry) 边，
            # 表示「循环条件为真时，跳转到循环体入口执行」；
            if body_entry:
                self.edges_cfg['cfg_true'].append((loop_sid, body_entry))

            # body的所有出口都回跳到循环头
            # 添加循环 “回溯” 控制流边：循环体执行完后（无 break/continue 时），
            # 需回跳到循环头重新判断条件，因此为循环体的每个出口添加 (exit_sid, loop_sid) 的 cfg_back 边
            for exit_sid in body_exits:
                self.edges_cfg['cfg_back'].append((exit_sid, loop_sid))

            # 循环的出口是false分支
            # 入口 loop_sid：进入循环必须先到 “循环头（条件判断点）”；
            # 出口 loop_sid：循环的 “终止出口” 是循环头
            # （只有当循环条件为假时，才会从 loop_sid 跳转到循环后的语句，而非继续回溯）。
            if next_sibling_entry is not None:
                self.edges_cfg['cfg_false'].append((loop_sid, next_sibling_entry))
            return loop_sid, [loop_sid]

        if node.type == 'do_statement':
            do_sid = self.sid_of_node[node]  # 这个sid现在代表条件判断点

            # 定义 do-while 内 break 的目标：跳转到「循环之后的第一个语句 sid」（与 while 逻辑一致）。
            new_break_target = self._next_stmt_sid_after(node)

            # 递归处理循环体，传递 new_break_target（break 目标）和
            # do_sid（continue 目标：continue 后跳回条件判断点）
            body_node = node.child_by_field_name('body')
            body_entry, body_exits = self._build_recursive(body_node, new_break_target, do_sid,next_sibling_entry)  # continue的目标是do_sid

            if body_entry:
                # do-while的入口就是body的入口，但它是由前面的语句连接的，这里不创建边
                # body的出口连接到do-while的条件判断点

                # 循环体→条件判断的连接：do-while 执行完循环体后，必须跳转到条件判断点，
                # 因此为循环体的每个出口添加 (exit_sid, do_sid) 的 cfg_next 边；
                for exit_sid in body_exits:
                    self.edges_cfg['cfg_next'].append((exit_sid, do_sid))

                # 条件判断为true，跳回body入口
                # 条件为真的回溯：若条件判断为真，需跳回循环体入口继续执行，
                # 添加 (do_sid, body_entry) 的 cfg_true 边；
                self.edges_cfg['cfg_true'].append((do_sid, body_entry))

                # 入口是body的入口，出口是条件判断点
                # 入口 body_entry：do-while 先执行体，因此进入循环的第一个语句是循环体入口；
                # 出口 [do_sid]：循环的终止出口是条件判断点（条件为假时，从 do_sid 跳转到循环后的语句）
                return body_entry, [do_sid]
            return None, []
        if node.type == 'switch_statement':
            switch_sid = self.sid_of_node[node]
            new_break_target = self._next_stmt_sid_after(node)  # break 的目标是 switch 之后
            body_node = node.child_by_field_name('body') # switch 体（通常是 compound_statement）

            # 收集所有 case/default 节点（尽量兼容不同语法名）
            CASE_TYPES = {
                'case_statement',  # tree-sitter-c
                'default_statement',
                'labeled_statement',
                'switch_label',
                'switch_rule',
            }
            # 在 body 下按出现顺序收集“case入口节点”
            case_nodes = []
            if body_node:
                for child in body_node.children:
                    if child.type in CASE_TYPES:
                        case_nodes.append(child)

            # 没有任何 case：把 switch 视作“可能直接跳到后继”
            all_exits = []
            # 空 switch 的控制流是 “直接跳转到 switch 之后的语句”
            if not case_nodes:
                if new_break_target is not None:
                    self.edges_cfg['cfg_next'].append((switch_sid, new_break_target))
                    all_exits.append(switch_sid)
                return switch_sid, all_exits  # 返回入口和出口

            # 从 switch 连到每个 case 入口（多路分支，使用 cfg_next 足矣）
            for c in case_nodes:
                entry_c, _ = self._build_recursive(c, new_break_target, None,next_sibling_entry)
                if entry_c is not None:
                    # 添加 switch 入口 → case 入口的边（表示可能跳转到该 case）
                    self.edges_cfg['cfg_next'].append((switch_sid, entry_c))

            # 逐个 case 处理其“语句区间”，并做穿透
            for i, c in enumerate(case_nodes):
                # 当前 case 的语句区间：从它自己到（下一个 case 之前）的所有兄弟节点
                start_idx = body_node.children.index(c) # 当前 case 在 body 子节点中的位置
                end_idx = len(body_node.children)  # 默认为 body 末尾
                if i + 1 < len(case_nodes):
                    # 结束位置设为下一个 case 的索引（不包含下一个 case）
                    end_idx = body_node.children.index(case_nodes[i + 1])

                # 串联当前 case 块内的所有语句（含嵌套控制流）
                prev_exits = None
                first_entry = None
                # 遍历当前 case 块内的所有子节点（从 start_idx 到 end_idx-1）
                for child in body_node.children[start_idx:end_idx]:
                    # 递归处理子节点，传递 break 目标（switch 之后）
                    entry_k, exits_k = self._build_recursive(child, new_break_target, None,next_sibling_entry)
                    if entry_k is not None:
                        if first_entry is None:
                            first_entry = entry_k
                        if prev_exits: # 若有前一个语句的出口
                    # 串联前一个语句出口 → 当前子节点入口（顺序执行）
                            for p in prev_exits:
                                self.edges_cfg['cfg_next'].append((p, entry_k))
                    prev_exits = exits_k

                # 若该 case 的区间存在“自然出口”（即 prev_exits 非空），则发生穿透：
                #   - 若有下一个 case：自然出口 -> 下一个 case 的入口
                #   - 若无下一个 case：自然出口 -> 计为 switch 的出口（等待上层接后继）
                if prev_exits: # prev_exits 非空表示未被 break 终止
                    if i + 1 < len(case_nodes):
                        # 获取下一个 case 的入口
                        next_entry, _ = self._build_recursive(case_nodes[i + 1], new_break_target, None,next_sibling_entry)
                        if next_entry is not None:
                            # 当前 case 出口 → 下一个 case 入口（穿透）
                            for p in prev_exits:
                                self.edges_cfg['cfg_next'].append((p, next_entry))
                    else:
                        # 若无下一个 case（最后一个 case）
                        # 最后一个 case 的自然出口：成为 switch 的出口
                        all_exits.extend(prev_exits)
            # 若可能没有匹配任何 case（无 default），从 switch 本身连到后继
            if break_target is not None:
                self.edges_cfg['cfg_next'].append((switch_sid, new_break_target))
                all_exits.append(switch_sid)


            return switch_sid, all_exits

        # 对于非语句、非控制流的节点，递归遍历其子节点
        if is_stmt(node):
            sid = self.sid_of_node.get(node)
            if sid is None: return None, []  # 非语句节点，直接忽略

            # return语句没有出口
            # return 是 “终止型语句”，执行后函数直接返回，不会进入后续语句，因此「出口列表为空」
            if node.type == 'return_statement':
                # print("-----------return")
                return sid, []

            # break/continue连接到上下文目标，也没有自己的出口
            # 如果break 处于循环 /switch 等有跳转目标的上下文
            if node.type == 'break_statement' and break_target is not None:
                # 添加控制流边：在 cfg_next（常规顺序跳转）中添加 (break语句sid, break_target)，
                # 表示 break 执行后跳转到目标语句；
                self.edges_cfg['cfg_next'].append((sid, break_target))
                return sid, []
            if node.type == 'continue_statement' and continue_target is not None:
                # 表示 continue 执行后跳回循环头
                self.edges_cfg['cfg_back'].append((sid, continue_target))
                return sid, []

            # case_statement 的出口由 switch 逻辑特殊处理，这里它自己没有出口
            if node.type == 'case_statement':
                return sid, []  # Fall-through is handled by switch

            # 其他简单语句，入口和出口都是自己
            # 这类语句执行后会顺序进入下一条语句，因此入口和出口都是自身 sid
            return sid, [sid]

        entry, exits = None, []
        for child in node.children:
            # 简单地递归下去，不串联，因为它们不是顺序执行的语句
            self._build_recursive(child, break_target, continue_target,next_sibling_entry)
        return None, []  # 这些节点本身不贡献CFG


@dataclass
class VarOcc:
    vid: int
    name: str
    pos_idx: int               # 叶子 token 的唯一索引（来自 index_to_code 的 id）
    span: Tuple[Tuple[int,int], Tuple[int,int]]  # ((row,col),(row,col))# ((行,列),(行,列))：变量在代码中的位置
    kind: str                  # "def" / "use" / "param" / "ret"


def extract_dataflow(code, lang):
    # 获取对应语言的解析器（如 parsers['c'] 是 C 语言解析器），并还原代码中的换行符。
    # code = code.replace("\\n", "\n")  # 还原换行符（处理转义字符，确保代码格式正确）
    parser = parsers[lang]
    tree = parser[0].parse(bytes(code, 'utf8'))
    root_node = tree.root_node
    # AST→token位置索引
    # 获取 token 位置：tree_to_token_index 从 AST 中提取所有叶子节点（即代码中的最小语法单元
    # ，如变量名、关键字）的位置信息（start_point 和 end_point 是行列坐标）。
    tokens_index = tree_to_token_index(root_node)  # 元组列表，这棵树所有叶子节点的 [(root_node.start_point,root_node.end_point)]
     # 按行分割代码，用于后续位置→代码映射
    code = code.splitlines()
    utils.GLOBAL_CODE_LINES = code
    # print(code)

    # 位置索引→代码令牌（论文3.1节，从位置提取对应的变量名/关键字/运算符）
    # 提取 token 文本：index_to_code_token 根据位置信息从代码中提取对应的文本（如变量名 a、关键字 if），
    code_tokens = [index_to_code_token(x, code) for x in tokens_index]  # 每个叶子节点对应的源代码
    # 构建“token位置→（唯一索引，代码片段）”映射（避免同名变量混淆，文档隐含需求）
    # 位置→索引映射：将每个 token 的位置映射到其唯一索引（idx）和文本，用于后续变量依赖分析。
    index_to_code = {}
    for idx, (index, code) in enumerate(zip(tokens_index, code_tokens)):
        index_to_code[index] = (idx, code)  # {(root_node.start_point,root_node.end_point)：(i,code)}

    # 步骤6：构建“唯一ID→位置索引”映射（用于后续变量位置回溯与验证）
    # 索引→位置映射：将唯一索引（idx）映射到位置信息，用于后续 pos_idx_to_span 的构建。
    index_table = {}
    for idx, (index, code) in enumerate(zip(tokens_index, code_tokens)):
        index_table[idx] = index  # {i:(root_node.start_point,root_node.end_point)}

    # 生成DFG
    # DFG格式：[(变量1, 位置1, 变量2, 位置2), ...]，表示变量1依赖变量2
    # 提取 DFG：调用语言专属的 DFG 提取函数
    # 从 AST 中提取变量依赖关系，生成原始 DFG。
    DFG, _ = parser[1](root_node, index_to_code, {})

    # 按变量位置排序DFG（确保依赖关系按代码执行顺序排列，便于后续分析）
    # 排序并返回：按变量位置索引排序 DFG，确保依赖关系的顺序与代码执行顺序一致，最终返回原始数据流信息。
    DFG = sorted(DFG, key=lambda x: x[1])
    return DFG, index_table, code_tokens  # 返回DFG、位置表、代码令牌
class DFGExtractor:
    def __init__(self, code: str, lang: str):
        self.code = code
        self.lang = lang
        self.lines = code.splitlines()
        # 获取原始 DFG、位置表、代码令牌
        self.raw_dfg, self.index_table, self.code_tokens = extract_dataflow(code, lang)
        # 反向映射：pos_idx → span（从 index_table 推导，index_table 是 {pos_idx: span}）
        self.pos_idx_to_span = {idx: span for idx, span in self.index_table.items()}

        # 最终输出结果
        self.var_occs: List[VarOcc] = []  # 变量出现节点
        self.edges_dfg: Dict[str, List[Tuple[int, int]]] = {  # DFG 边
            "computedFrom": [],
            "comesFrom": [],
        }



    def build(self):
        """核心逻辑：从 raw_dfg 生成 VarOcc 和 DFG 边"""

        # 收集所有变量出现（去重），确定属性（def/use）
        # 确保 “同一位置（pos_idx）的同一变量（name）” 只记录一次，避免重复生成 VarOcc。
        var_occ_map = {}  # 键：(pos_idx, name)，值：kind（def/use），避免重复
        for dfg_entry in self.raw_dfg:
            # raw_dfg 每个条目格式：(变量名, pos_idx, 依赖类型, 依赖变量名列表, 依赖pos_idx列表)
            name, target_pos_idx, rel_type, src_names, src_pos_idxs = dfg_entry

            # 目标变量（被赋值/定义的变量）→ kind 为 "def"
            target_key = (target_pos_idx, name)

            # 标记 “目标变量” 为 def：
            # name 是 “被赋值的变量”
            # 在 target_pos_idx 位置是 “定义” 行为（首次赋值或覆盖赋值），因此 kind 设为 def。
            if target_key not in var_occ_map:
                var_occ_map[target_key] = "def"

            # 依赖变量（被使用的变量）→ kind 为 "use"
            # 标记 “依赖变量” 为 use：
            # src_names 是 “被使用的变量”
            # 在 src_pos_idx 位置是 “使用” 行为（读取变量值参与计算），因此 kind 设为 use。
            for src_name, src_pos_idx in zip(src_names, src_pos_idxs):
                src_key = (src_pos_idx, src_name)
                if src_key not in var_occ_map:
                    var_occ_map[src_key] = "use"

        # 生成 VarOcc 列表，分配 vid，并建立 pos_idx→vid 映射
        pos_idx_to_vid = {}
        vid = 0
        # 按 pos_idx 排序，确保变量出现顺序与代码执行顺序一致
        sorted_var_occs = sorted(var_occ_map.items(), key=lambda x: x[0][0])

        # 逐个处理每个去重后的变量出现记录。
        for (pos_idx, name), kind in sorted_var_occs:
            # 从 pos_idx_to_span 获取变量的位置 span
            # span 是变量在代码中的 “具体位置信息”
            span = self.pos_idx_to_span.get(pos_idx)
            if span is None:
                continue  # 跳过无效位置

            # 创建 VarOcc 对象
            var_occ = VarOcc(
                vid=vid,
                name=name,
                pos_idx=pos_idx,
                span=span,
                kind=kind
            )
            # print("++++++++++",name)

            # vid 唯一标识、name 变量名、pos_idx 位置索引、span 代码位置、kind def/use
            self.var_occs.append(var_occ)
            # 将 pos_idx 与当前 vid 关联，存入 pos_idx_to_vid
            pos_idx_to_vid[pos_idx] = vid  # 记录 pos_idx 与 vid 的映射
            # 为下一个 VarOcc 分配新 ID
            vid += 1

        # 从 raw_dfg 生成 DFG 边（source_vid → target_vid）
        for dfg_entry in self.raw_dfg:
            name, target_pos_idx, rel_type, src_names, src_pos_idxs = dfg_entry

            # 获取目标变量的 vid
            target_vid = pos_idx_to_vid.get(target_pos_idx)
            if target_vid is None:
                continue  # 跳过无效目标变量

            # 遍历所有依赖变量，生成边
            # 遍历每个依赖变量的 src_pos_idx，查 pos_idx_to_vid 得到 src_vid
            for src_pos_idx in src_pos_idxs:
                src_vid = pos_idx_to_vid.get(src_pos_idx)
                if src_vid is None:
                    continue  # 跳过无效依赖变量

                # 根据依赖类型分配边类型
                # 根据 rel_type（依赖类型）将边分类存入 self.edges_dfg（字典，键是边类型，值是边列表）：
                # computedFrom 边：表示 “目标变量的值由依赖变量计算而来”
                # comesFrom 边：表示 “目标变量的值直接来源于依赖变量”
                # 兜底逻辑：未定义的边类型统一归入 comesFrom，确保兼容性。
                if rel_type == "computedFrom":
                    self.edges_dfg["computedFrom"].append((src_vid, target_vid))
                else:  # "comesFrom" 或其他未定义类型，统一归入 "comesFrom"
                    self.edges_dfg["comesFrom"].append((src_vid, target_vid))

        return self.var_occs, self.edges_dfg


def attach_var_to_stmt(var_occs: List[VarOcc], stmts: List[Stmt], code_str: str) -> List[Tuple[int, int]]:

    #  构建从 (row, col) 到线性偏移量的转换器
    line_starts = [0]
    for i, char in enumerate(code_str):
        if char == '\n':
            line_starts.append(i + 1)

    def get_pos(point):
        if point.row >= len(line_starts): return len(code_str)
        return line_starts[point.row] + point.column

    # 预计算所有 Stmt 的线性区间 [start, end) 和宽度
    stmt_ranges = []
    for s in stmts:
        start_pos = get_pos(s.start_point)
        end_pos = get_pos(s.end_point)
        stmt_ranges.append({
            'sid': s.sid, 'type': s.type,
            'start': start_pos, 'end': end_pos, 'width': end_pos - start_pos
        })

    attaches = []
    # print("\n--- Attaching Variables to Statements ---")
    for v in var_occs:
        v_start = get_pos(v.span[0])
        v_end = get_pos(v.span[1])
        # print(f"Var (vid={v.vid}, name='{v.name}', span=[{v_start}, {v_end}), text='{code_str[v_start:v_end]}')")


        # 找到所有包含该变量的 Stmt 容器
        candidates = [
            s for s in stmt_ranges
            if s['start'] <= v_start and v_end <= s['end']
        ]

        if candidates:
            # 调试打印所有候选者
            # for cand in candidates:
            #
            #     print(f"  -> Candidate: Stmt(sid={cand['sid']}, ..., text='{code_str[cand['start']:cand['end']]}')")
            # 从所有容器中，选择宽度最小的那个（最内层）
            best_stmt = min(candidates, key=lambda s: s['width'])
            # print(f"  ==> Best Fit: Stmt(sid={best_stmt['sid']}, type='{best_stmt['type']}')\n")
            attaches.append((v.vid, best_stmt['sid']))
        # else:
        #     print(f"  ==> No containing statement found for Var (vid={v.vid}, name='{v.name}')\n")

    return attaches

# 整合控制流（CFG）、数据流（DFG）和归属边，构建完整的异构程序图（DGLHeteroGraph）。
# 调用CFGBuilder生成语句节点和 CFG 边；
# 调用DFGExtractor生成变量出现节点和 DFG 边；
# 调用attach_var_to_stmt生成归属边；
# 按 DGL 异构图格式组装所有节点和边，返回图对象、元数据和原始节点信息。
class GraphBuilder:

    def __init__(self, code: str, your_dfg_c_fn, your_tree_to_token_index_fn, your_index_to_code_token_fn):
        self.code = code
        self.lines = code.splitlines()
        parser = parsers['c']
        self.tree = parser[0].parse(bytes(code, 'utf8'))
        self.root = self.tree.root_node # AST根节点



    def build_dgl_graph(self) -> Tuple[dgl.DGLHeteroGraph, Dict[str, Any], 'ProgramGraph']:  # ProgramGraph 是为了后续编码
        # 1) 语句 + CFG
        # 1) 构建语句节点和CFG边
        cfg_builder = CFGBuilder(self.code)
        # stmts, edges_cfg = cfg_builder.build()
        stmts, edges_cfg, comments, comment_to_cfg, cfg_to_comment = cfg_builder.build()
        # # -------------------------- 打印验证结果 --------------------------
        # print("=== 1. 提取的注释列表 ===")
        # for comment in comments:
        #     print(comment)
        #
        # print("\n=== 2. 注释→CFG节点关联（每行注释对应哪些CFG节点） ===")
        # for cid, sids in comment_to_cfg.items():
        #     comment = next(c for c in comments if c.cid == cid)
        #     cfg_nodes = [f"SID{sid} ({next(s for s in stmts if s.sid == sid).text.strip()})" for sid in sids]
        #     print(f"Comment{cid} ('{comment.content}') → {cfg_nodes}")
        #
        # print("\n=== 3. CFG节点→注释关联（每个CFG节点对应哪些注释） ===")
        # for sid in sorted(cfg_to_comment.keys()):
        #     cids = cfg_to_comment[sid]
        #     stmt = next(s for s in stmts if s.sid == sid)
        #     comments_str = [f"Comment{cid} ('{next(c for c in comments if c.cid == cid).content}')" for cid in cids]
        #     print(f"CFG节点SID{sid} ('{stmt.text.strip()}') → {comments_str}")
        # # 返回STMT对象列表，和边列表

        # 2) VarOcc + DFG
        # 2) 构建变量出现节点和DFG边
        # dfg_ext = DFGExtractor(self.code, self.root, self.index_to_code, self.tokens_index, self.your_dfg_c_fn)
        dfg_extractor = DFGExtractor(self.code, 'c')
        var_occs, edges_dfg = dfg_extractor.build()

        # 3) VarOcc → Statement 归属
        # 3) 构建变量→语句的归属边
        attaches = attach_var_to_stmt(var_occs, stmts,self.code)

        # 为注释节点创建ID映射（确保DGL节点ID从0开始连续）
        # 假设comment.cid是原始ID，这里映射为0,1,2...的图节点ID
        comment_id_map = {comment.cid: idx for idx, comment in enumerate(comments)}
        num_comments = len(comments)

        # 构建注释→语句的边（Comment → Stmt）：基于comment_to_cfg
        comment_to_stmt_edges = []
        for cid, sids in comment_to_cfg.items():
            comment_idx = comment_id_map[cid]  # 注释在图中的节点ID
            for sid in sids:
                # 假设Stmt的原始sid直接作为图中的节点ID（如果不是需要类似映射）
                comment_to_stmt_edges.append((comment_idx, sid))

        # 组装DGL异构图
        graph_data = {} # 存储图数据：{(源节点类型, 边类型, 目标节点类型): (源节点列表, 目标节点列表)}

        # 将边列表转换为DGL所需的(源节点ID列表, 目标节点ID列表)格式
        def _get_pairs(edge_list):
            if not edge_list:
                return ([], [])
            src, dst = zip(*edge_list)
            # return tuple(zip(*edge_list))  # 解压边列表为两个列表
            return list(src), list(dst)

        # --- 建图前的 sanity print ---
        def _n(x):
            return 0 if not x else len(x)

        # print("==== sanity counts ====")
        # print("stmts:", len(stmts), "varoccs:", len(var_occs))
        # for k in ("cfg_next", "cfg_true", "cfg_false", "cfg_back"):
        #     print(f"edges_cfg[{k}]:", _n(edges_cfg.get(k)))
        # for k in ("computedFrom", "comesFrom"):
        #     print(f"edges_dfg[{k}]:", _n(edges_dfg.get(k)))
        # print("attaches:", _n(attaches))
        # print("========================")
        # CFG 边
        # 添加CFG边（Stmt→Stmt）
        # graph_data[('Stmt', 'cfg_next', 'Stmt')] = _get_pairs(edges_cfg['cfg_next'])
        # graph_data[('Stmt', 'cfg_true', 'Stmt')] = _get_pairs(edges_cfg['cfg_true'])
        # graph_data[('Stmt', 'cfg_false', 'Stmt')] = _get_pairs(edges_cfg['cfg_false'])
        # graph_data[('Stmt', 'cfg_back', 'Stmt')] = _get_pairs(edges_cfg['cfg_back'])
        # graph_data[('Stmt', 'cfg_case', 'Stmt')] = _get_pairs(edges_cfg['cfg_case'])
        # 1. 合并所有 cfg 边为统一的 'cfg' 边
        cfg_edge_types = ['cfg_next', 'cfg_true', 'cfg_false', 'cfg_back', 'cfg_case']
        all_cfg_edges = []
        for edge_type in cfg_edge_types:
            all_cfg_edges.extend(edges_cfg.get(edge_type, []))
        graph_data[('Stmt', 'cfg', 'Stmt')] = _get_pairs(all_cfg_edges)

        dfg_edge_types = ['computedFrom', 'comesFrom']
        all_dfg_edges = []
        for edge_type in dfg_edge_types:
            all_dfg_edges.extend(edges_dfg.get(edge_type, []))
        graph_data[('VarOcc', 'dfg', 'VarOcc')] = _get_pairs(all_dfg_edges)
        # 2. 其他边（DFG + 归属边）保持不变
        # graph_data[('VarOcc', 'computedFrom', 'VarOcc')] = _get_pairs(edges_dfg['computedFrom'])
        # graph_data[('VarOcc', 'comesFrom', 'VarOcc')] = _get_pairs(edges_dfg['comesFrom'])
        # graph_data[('VarOcc', 'attachesTo', 'Stmt')] = _get_pairs(attaches)

        # DFG 边
        # # 添加DFG边（VarOcc→VarOcc）
        # graph_data[('VarOcc', 'computedFrom', 'VarOcc')] = _get_pairs(edges_dfg['computedFrom'])
        # graph_data[('VarOcc', 'comesFrom', 'VarOcc')] = _get_pairs(edges_dfg['comesFrom'])

        # 归属边
        # 添加归属边（VarOcc→Stmt）
        graph_data[('VarOcc', 'attachesTo', 'Stmt')] = _get_pairs(attaches)

        graph_data[('Comment', 'comments_on', 'Stmt')] = _get_pairs(comment_to_stmt_edges)

        # 定义节点数量字典
        num_nodes_dict = {
            'Stmt': len(stmts),
            'VarOcc': len(var_occs),
            'Comment': num_comments  # 新增注释节点数量
        }
        # print(num_nodes_dict)
        # print(var_occs)
        # print(len(var_occs))
        # print(graph_data)
        # 创建DGL异构图
        g = dgl.heterograph(graph_data, num_nodes_dict=num_nodes_dict)
        # print(f"Graph type: {type(g)}")

        # 图元数据
        meta = {
            # "num_stmts": len(stmts),
            # "num_varoccs": len(var_occs),
            # "stmts": {s.sid: s for s in stmts},
            # "varoccs": {v.vid: v for v in var_occs},
            "num_stmts": len(stmts),
            "num_varoccs": len(var_occs),
            "num_comments": num_comments,  # 新增
            "stmts": {s.sid: s for s in stmts},
            "varoccs": {v.vid: v for v in var_occs},
            "comments": {c.cid: c for c in comments},  # 新增：原始注释信息
            "comment_id_map": comment_id_map  # 新增：注释原始ID到图节
        }

        # print(meta)

        # pg = ProgramGraph(stmts, var_occs, ...)  # 构造一个临时的 ProgramGraph 对象

        pg = type('ProgramGraph', (object,), {
            'stmts': {s.sid: s for s in stmts},
            'varoccs': {v.vid: v for v in var_occs}
        })()

        return g, meta, pg


    def build_pyg_graph(self) -> Tuple[HeteroData, Dict[str, Any], 'ProgramGraph']:  # PyG迁移修改：返回HeteroData
        # 1) 语句 + CFG（原有逻辑完全不变）
        cfg_builder = CFGBuilder(self.code)
        stmts, edges_cfg, comments, comment_to_cfg, cfg_to_comment = cfg_builder.build()

        dfg_extractor = DFGExtractor(self.code, 'c')
        var_occs, edges_dfg = dfg_extractor.build()

        # 3) VarOcc → Statement 归属（原有逻辑完全不变）
        attaches = attach_var_to_stmt(var_occs, stmts, self.code)

        # 为注释节点创建ID映射（原有逻辑完全不变）
        comment_id_map = {comment.cid: idx for idx, comment in enumerate(comments)}
        num_comments = len(comments)

        # 构建注释→语句的边（Comment → Stmt）（原有逻辑完全不变）
        comment_to_stmt_edges = []
        stmt_to_comment_edges = []
        for cid, sids in comment_to_cfg.items():
            comment_idx = comment_id_map[cid]
            for sid in sids:
                comment_to_stmt_edges.append((comment_idx, sid))
                # 反向边：Stmt → Comment（新增）
                stmt_to_comment_edges.append((sid, comment_idx))
        # PyG迁移修改：初始化HeteroData（替代DGL的graph_data）
        data = HeteroData()

        # 将边列表转换为PyG所需的(2, E)长张量格式（替代DGL的_get_pairs）
        def _to_pyg_edge(edge_list):
            if not edge_list:
                return torch.empty(2, 0, dtype=torch.long)
            src, dst = zip(*edge_list)
            return torch.stack([torch.tensor(src, dtype=torch.long),
                                torch.tensor(dst, dtype=torch.long)], dim=0)

        # --- 建图前的 sanity print（原有逻辑完全不变）---
        def _n(x):
            return 0 if not x else len(x)

        # 1. 构建Stmt→Stmt的CFG边（原有边提取逻辑不变，仅转换格式）
        cfg_edge_types = ['cfg_next', 'cfg_true', 'cfg_false', 'cfg_back', 'cfg_case']
        all_cfg_edges = []
        for edge_type in cfg_edge_types:
            all_cfg_edges.extend(edges_cfg.get(edge_type, []))
        data[('Stmt', 'cfg', 'Stmt')].edge_index = _to_pyg_edge(all_cfg_edges)  # PyG迁移修改

        # 2. 构建VarOcc→VarOcc的DFG边（原有边提取逻辑不变，仅转换格式）
        dfg_edge_types = ['computedFrom', 'comesFrom']
        all_dfg_edges = []
        for edge_type in dfg_edge_types:
            all_dfg_edges.extend(edges_dfg.get(edge_type, []))
        data[('VarOcc', 'dfg', 'VarOcc')].edge_index = _to_pyg_edge(all_dfg_edges)  # PyG迁移修改

        # 3. 构建VarOcc→Stmt的attachesTo边（原有边提取逻辑不变，仅转换格式）
        data[('VarOcc', 'attachesTo', 'Stmt')].edge_index = _to_pyg_edge(attaches)  # PyG迁移修改

        # 4. 构建Comment→Stmt的comments_on边（原有边提取逻辑不变，仅转换格式）
        data[('Comment', 'comments_on', 'Stmt')].edge_index = _to_pyg_edge(comment_to_stmt_edges)  # PyG迁移修改
        # 新增：Stmt→Comment的反向边（命名为'commented_by'，表示“被...注释”）
        data[('Stmt', 'commented_by', 'Comment')].edge_index = _to_pyg_edge(stmt_to_comment_edges)

        # FIX 2: 必须显式设置 num_nodes，否则 PyG 合批会丢失没有边的孤立节点
        data['Stmt'].num_nodes = len(stmts)
        data['VarOcc'].num_nodes = len(var_occs)
        data['Comment'].num_nodes = len(comments)
        # 图元数据（原有逻辑完全不变，新增节点数量用于后续验证）
        meta = {
            "num_stmts": len(stmts),
            "num_varoccs": len(var_occs),
            "num_comments": num_comments,
            "stmts": {s.sid: s for s in stmts},
            "varoccs": {v.vid: v for v in var_occs},
            "comments": {c.cid: c for c in comments},
            "comment_id_map": comment_id_map
        }

        # 构造临时ProgramGraph对象（原有逻辑完全不变）
        pg = type('ProgramGraph', (object,), {
            'stmts': {s.sid: s for s in stmts},
            'varoccs': {v.vid: v for v in var_occs}
        })()

        return data, meta, pg  # PyG迁移修改：返回HeteroData




# --------------------------
# 7) R-GCN（异构）分类器（函数级）
# --------------------------

# class VulClassifierDGL(nn.Module):
#     """
#     DGL 版异构图分类器
#     - 使用 HeteroGraphConv 包装每个关系的卷积层 (这里用 SAGEConv)
#     - 聚合 Stmt 和 VarOcc 的输出向量进行分类
#     """
#
#     def __init__(self, etypes, in_dim=768, hidden_dim=256, out_dim=128, num_layers=1):
#         super().__init__()
#
#         # 输入：[N_stmt_total, 768]；输出：[N_stmt_total, 256]
#         self.proj_stmt = nn.Linear(in_dim, hidden_dim)
#         # 输入：[N_var_total, 768]；输出：[N_var_total, 256]
#         self.proj_var = nn.Linear(in_dim, hidden_dim)
#
#         # 2. GNN 层：多层 HeteroGraphConv（支持异构图，每种边类型对应一个 SAGEConv）
#         self.layers = nn.ModuleList()
#         for _ in range(num_layers):
#             # 为每种边类型都创建一个 SAGEConv 层
#             conv_dict = {
#                 etype: SAGEConv(hidden_dim, hidden_dim, 'mean') # 输入输出均为 [N_node, 256]
#                 for etype in etypes
#             }
#             # 用HeteroGraphConv包装，支持异构图卷积
#             self.layers.append(HeteroGraphConv(conv_dict, aggregate='mean'))
#
#         self.readout =ClassificationHead(
#             in_dim=hidden_dim * 2  # 输入维度=256*2=512，与图特征维度匹配
#         )
#
#     def forward(self, g: dgl.DGLHeteroGraph, stmt_x, var_x):
#         # g：DGL 异构图（batch 图，包含 B 个样本的图结构）
#         # stmt_x：Stmt 节点的初始编码 → [N_stmt_total, 768]（N_stmt_total = 所有样本的 N_stmt 之和）
#         # var_x：VarOcc 节点的初始编码 → [N_var_total, 768]（N_var_total = 所有样本的 N_var 之和）
#
#         # 初始化特征
#         # 1. 初始化节点特征（投影到隐藏维度）
#         # 1. 初始特征投影：CodeBERT 768 维 → GNN 256 维
#         h = {
#             'Stmt': self.proj_stmt(stmt_x).to(g.device),    # 语句节点特征
#             'VarOcc': self.proj_var(var_x).to(g.device)     # 变量节点特征
#         }
#
#         # GNN 传播
#         for layer in self.layers:
#             # 每一层后，h['Stmt'] 仍为 [N_stmt_total, 256]，h['VarOcc'] 仍为 [N_var_total, 256]
#             h = layer(g, h)
#             # print(h)
#         # 3. 图级别特征聚合
#         with g.local_scope():  # 局部作用域，避免修改原图数据
#             # 读出
#             # 将更新后的特征存入图节点
#             # g.ndata['h']['Stmt']: [N_stmt_total, 256]
#             g.nodes['Stmt'].data['h'] = h['Stmt']
#             # g.ndata['h']['VarOcc']: [N_var_total, 256]
#             g.nodes['VarOcc'].data['h'] = h['VarOcc']
#
#             # 对两种节点分别进行全局平均池化（聚合所有节点特征为图表示）
#             # dgl.mean_nodes 会自动按 batch 拆分，每个样本的节点特征平均为 1 个向量
#             stmt_pool = dgl.mean_nodes(g, 'h', ntype='Stmt') # [B, 256]（每个样本的 Stmt 节点平均特征）
#             var_pool = dgl.mean_nodes(g, 'h', ntype='VarOcc')# [B, 256]（每个样本的 VarOcc 节点平均特征）
#
#             # 拼接两种节点的聚合特征，作为图的最终表示：Stmt 256 维 + VarOcc 256 维 → 512 维
#             graph_repr = torch.cat([stmt_pool, var_pool], dim=-1) # [B, 256*2=512]（每个样本的最终图特征）
#         # 4. 分类预测（输出缺陷概率的对数几率）
#         # logits = self.readout(graph_repr).squeeze(-1)
#         logits = self.readout(graph_repr)# [B, 1]（每个样本的预测值，输入 BCEWithLogitsLoss）
#         return logits


import re
# 供你扩展的“常见无害宏/属性”白名单：统一删空即可（不会改变语义）

# 可按需扩展（不会改变语义的标注/宏）
# 1. 保留一个精简但有效的“无害宏”列表
_NEUTRAL_MACROS = r"""
    _U_ | WS_DLL_PUBLIC | WS_DLL_LOCAL | WS_NORETURN | WS_PURE |
    G_GNUC_UNUSED | G_GNUC_CONST | G_GNUC_WARN_UNUSED_RESULT |
    __unused | __UNUSED__ | UNUSED |
    __forceinline | __inline__ | inline | ossl_inline
"""
_NEUTRAL_RE = re.compile(rf"\b(?:{_NEUTRAL_MACROS})\b", re.X)

# 2. 只定义高回报、低风险的正则表达式
_PREPROCESSOR_DIRECTIVE_RE = re.compile(r"^\s*#.*$", re.MULTILINE)  # 匹配并移除 #define, #include 等预处理指令
_TOKEN_PASTE_RE = re.compile(r"##")  # 匹配必须移除的 ## 连接符
_PLACEHOLDER_PREFIX = "__COMMENT_PLACEHOLDER__"
def _protect_comments(text: str) -> Tuple[str, List[str]]:
    """
    用占位符保护真正的 C 注释（// ... 或 /* ... */），不会误匹配字符串/字符常量里的伪注释。
    返回 (替换后的文本, 注释列表)
    """
    out = []
    comments: List[str] = []

    i, n = 0, len(text)
    IN_NONE, IN_SL, IN_BL, IN_SQ, IN_DQ = range(5)   # 无、单行注释、块注释、单引号、双引号
    st = IN_NONE
    esc = False

    while i < n:
        ch = text[i]
        nxt = text[i+1] if i+1 < n else ""

        if st == IN_NONE:
            if ch == "'" and nxt != "'" :
                out.append(ch); st = IN_SQ; i += 1; continue
            if ch == '"':
                out.append(ch); st = IN_DQ; i += 1; continue
            if ch == '/' and nxt == '/':
                # 单行注释
                j = i+2
                while j < n and text[j] != '\n':
                    j += 1
                cmt = text[i:j]
                ph = f"{_PLACEHOLDER_PREFIX}{len(comments)}__"
                comments.append(cmt)
                out.append(ph)
                if j < n and text[j] == '\n':  # ← 关键：补回换行
                    out.append('\n')
                    j += 1
                i = j
                continue
            if ch == '/' and nxt == '*':
                # 块注释
                j = i+2
                while j < n-1 and not (text[j] == '*' and text[j+1] == '/'):
                    j += 1
                j = min(j+2, n)  # 包含 '*/'
                cmt = text[i:j]
                ph = f"{_PLACEHOLDER_PREFIX}{len(comments)}__"
                comments.append(cmt)
                out.append(ph)
                i = j
                continue

            out.append(ch); i += 1; continue

        elif st == IN_SQ:
            # 单引号内，处理转义
            out.append(ch)
            if esc: esc = False
            elif ch == '\\': esc = True
            elif ch == "'": st = IN_NONE
            i += 1; continue

        elif st == IN_DQ:
            # 双引号内，处理转义
            out.append(ch)
            if esc: esc = False
            elif ch == '\\': esc = True
            elif ch == '"': st = IN_NONE
            i += 1; continue

    return "".join(out), comments
# def _restore_comments(text: str, comments: List[str]) -> str:
#     for idx, c in enumerate(comments):
#         ph = f"{_PLACEHOLDER_PREFIX}{idx}__"
#         text = text.replace(ph, c)
#     return text
def _restore_comments(text: str, comments: List[str]) -> str:
    for idx, c in enumerate(comments):
        ph = f"{_PLACEHOLDER_PREFIX}{idx}__"
        text = text.replace(ph, c)
    return text
def prepare_c_source(raw: str) -> Tuple[str, bytes]:
    """
    一个健壮且简洁的C代码清洗函数，遵循“抓大放小”原则。
    """
    # 步骤1：基础解码和转义 (来自你的第一版，非常有效)
    if isinstance(raw, (bytes, bytearray)):
        text = raw.decode("utf-8", errors="ignore")
    else:
        text = str(raw)

    # 强烈建议保留：处理数据集中常见的转义字符问题
    try:
        # 这个操作可能对某些格式正确的文本抛出异常，所以加上try-except
        text = text.encode("utf-8").decode("unicode_escape", errors="ignore")
    except Exception:
        pass  # 如果失败，则使用原始文本
        # 2) 在任何清理前，先保护注释
    text, saved = _protect_comments(text)
    # 步骤2：高回报、低风险的宏处理
    # 2.1 移除所有预处理指令行（#define, #include等），因为它们不是有效的函数体语句
    text = _PREPROCESSOR_DIRECTIVE_RE.sub("/* PREPROCESSOR REMOVED */", text)

    # 2.2 替换token-pasting操作符，这是导致解析失败的常见原因
    text = _TOKEN_PASTE_RE.sub(" ", text)

    # 步骤3：移除常见的无害宏和属性 (来自你的第一版)
    text = _NEUTRAL_RE.sub("", text)
    # 保留对 __attribute__ 和 __declspec 的清理，它们很常见且安全
    text = re.sub(r"__attribute__\s*\(\([^()]*\)\)", "", text)
    text = re.sub(r"__declspec\s*\([^()]*\)", "", text)
    # 4) 恢复注释
    text = _restore_comments(text, saved)
    # 步骤4：常规代码格式化
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    clean_str = re.sub(r"\n+", "\n", text).strip()  # 合并多余换行并去除首尾空白

    return clean_str, clean_str.encode("utf-8")


def demo_dgl():
    code = r"""
      /* Get the public key from X.509 certificate */\nMETHOD(certificate_t, get_public_key, public_key_t*, private_x509_cert_t* this) {\n    /* Increment reference count of public key */\n    this->public_key->get_ref(this->public_key);\n    /* Return the public key */\n    return this->public_key;\n} """
    code = code.replace("\\n", "\n")
    # code=remove_comments_and_docstrings(code,'c')
    code_str,code=prepare_c_source(code)
    # print(code_str)

    # 假设外部DFG函数已定义（实际使用时需传入具体实现）
    # gb = GraphBuilder(code, DFG_c, tree_to_token_index, index_to_code_token)
    # g, meta, pg_for_encoding = gb.build_dgl_graph()
    gb = GraphBuilder(
        code=code_str,  # 第1个参数：代码字符串
        your_dfg_c_fn=DFG_c,  # 第2个参数：DFG生成函数
        your_tree_to_token_index_fn=tree_to_token_index,  # 第3个参数：AST→token索引函数
        your_index_to_code_token_fn=index_to_code_token  # 第4个参数：token索引→原始token函数
    )
    g, meta, pg_for_encoding = gb.build_dgl_graph()
    print("DGL Graph meta:", meta)  # 输出图元数据（节点数量）
    print("DGL Graph:", g)          # 输出图结构信息
    print("pg_for_encoding:",pg_for_encoding)
    # 2) 文本编码
    # 2) 生成节点文本特征（用CodeBERT编码）
    # enc = TextEncoder(model_name="/rhome/baotie/hyy/codebert/codebert-base")
    # # features = encode_nodes_dgl(pg_for_encoding, enc)
    # node_features = encode_nodes_dgl(meta, enc)  # 传入 meta 推导归属关系
    # # print("\n=== 节点特征形状 ===")
    # # print(f"Stmt 特征：{node_features['Stmt'].shape}")
    # # print(f"VarOcc 特征：{node_features['VarOcc'].shape}")
    #
    # # 3) 模型与前向
    # # 3) 模型初始化与前向传播
    # # model = VulClassifierDGL(g.etypes, in_dim=features['Stmt'].size(-1), hidden_dim=256)
    # # 3. 模型前向传播（预测漏洞概率）
    # model = VulClassifierDGL(
    #     etypes=g.etypes,  # 传入图的边类型
    #     in_dim=node_features['Stmt'].size(-1),  # CodeBERT 输出维度 768
    #     hidden_dim=256,
    #     out_dim=128
    # )
    #
    # # 将特征移动到与模型相同的设备
    # device = next(model.parameters()).device
    # g = g.to(device)
    # stmt_x = node_features['Stmt'].to(device)
    # var_x = node_features['VarOcc'].to(device)
    #
    # # 预测缺陷概率
    # logits = model(g, stmt_x, var_x)
    # prob = torch.sigmoid(logits)
    # # print("Vulnerability probability (DGL version):", float(prob))


if __name__ == "__main__":
    demo_dgl()