"""决定标准层内容的那部分代码的摘要。

同一格式版本下，构建逻辑仍可能改变；旧逻辑生成的库文件摘要自洽，只看版本与摘要分不出来。
因此构建时把这份摘要写进清单，打开时与当前代码比对，不同即须由原始段重建。

范围由 import 关系推出，从构建入口起逐个文件跟下去，新增的依赖自动计入，不靠人维护名单。
按字节计，只改注释也算改变：宁可多重建一次，不靠人判断改动是否影响结果。
"""

import ast
from pathlib import Path

import kqr
from kqr.core.canonical import digest, sha256

ENTRY = "kqr.book.build"
APART = {"kqr.build"}  # 只用到输出目录的检查，不影响表的内容；计入会牵进天气等无关代码


def _file(root: Path, module: str) -> Path | None:
    path = root.joinpath(*module.split("."))
    return next((p for p in (path / "__init__.py", path.with_suffix(".py")) if p.is_file()), None)


def builder_files(root: Path, entry: str = ENTRY) -> dict[str, Path]:
    """entry 直接或间接导入的 kqr 模块，含函数内的导入与各级包。"""
    found, todo = {}, [entry]
    while todo:
        module = todo.pop()
        if module in found or module in APART or module.split(".")[0] != "kqr" or (path := _file(root, module)) is None:
            continue
        found[module] = path
        if "." in module:
            todo.append(module.rpartition(".")[0])
        package = module.split(".") if path.name == "__init__.py" else module.split(".")[:-1]
        for node in ast.walk(ast.parse(path.read_bytes())):
            if isinstance(node, ast.Import):
                todo += [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                base = ".".join([*(package[: len(package) - node.level + 1] if node.level else []), *([node.module] if node.module else [])])
                todo += [base, *(f"{base}.{a.name}" for a in node.names)]
    return found


def builder_sha256(root: Path) -> str:
    return digest({module: sha256(path.read_bytes()) for module, path in builder_files(root).items()})


BUILDER_SHA256 = builder_sha256(Path(kqr.__file__).parent.parent)  # 载入时即取：构建可能持续很久，其间代码文件被更新也不会记错
