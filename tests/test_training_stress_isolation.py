"""Static transitive import guard for evaluation-only scenarios."""
import ast
from pathlib import Path
import unittest

REPO = Path(__file__).resolve().parents[1]


def imports(text, module):
    result = set()
    for node in ast.walk(ast.parse(text)):
        if isinstance(node, ast.Import):
            result.update(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            parts = module.split('.')[:-1]
            if node.level:
                parts = parts[:len(parts)-node.level+1]
                base = '.'.join(parts + ([node.module] if node.module else []))
            else:
                base = node.module or ''
            result.add(base)
            result.update(base+'.'+a.name for a in node.names)
        elif isinstance(node, ast.Call) and node.args:
            f = node.func
            dynamic = isinstance(f, ast.Name) and f.id == '__import__'
            dynamic |= isinstance(f, ast.Attribute) and f.attr == 'import_module'
            if dynamic and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str):
                result.add(node.args[0].value)
    return result


def stress_paths(graph, roots):
    pending = [(root, [root]) for root in roots]; visited=set(); forbidden=[]
    while pending:
        name, path = pending.pop()
        if {'stress_eval', 'p3_diagnostic'}.intersection(name.split('.')):
            forbidden.append(path); continue
        if name in visited:
            continue
        visited.add(name)
        for child in graph.get(name, ()):
            pending.append((child, path+[child]))
    return forbidden


class TrainingIsolationTests(unittest.TestCase):
    def test_recognizes_relative_and_literal_dynamic_imports(self):
        names=imports('from . import stress_eval, p3_diagnostic\nfrom .stress_eval import run\n'
                      'importlib.import_module("hw2_dexhand.student.stress_eval")',
                      'hw2_dexhand.student.distill')
        self.assertIn('hw2_dexhand.student.stress_eval', names)
        self.assertIn('hw2_dexhand.student.p3_diagnostic', names)
        self.assertTrue(stress_paths({'trainer': {'helper'}, 'helper': names}, ['trainer']))

    def test_training_transitive_graph_excludes_stress_eval(self):
        graph={}
        for directory, prefix in ((REPO/'src', ''), (REPO/'scripts', 'scripts.')):
            for path in directory.rglob('*.py'):
                name=prefix+'.'.join(path.relative_to(directory).with_suffix('').parts)
                if name.endswith('.__init__'):
                    name=name[:-9]
                graph[name]=imports(path.read_text(encoding='utf-8-sig'), name)
        required={'hw2_dexhand.student.distill','hw2_dexhand.student.models',
                  'hw2_dexhand.student.rewards','hw2_dexhand.student.training_perturbations',
                  'hw2_dexhand.student.numerics','hw2_dexhand.student.layout',
                  'scripts.p3_rma_pipeline'}
        self.assertTrue(required.issubset(graph), required-graph.keys())
        # Include current/future training helpers, while allowing separate evaluation scripts.
        roots=required|{n for n in graph if n.startswith('hw2_dexhand.student.gpu_training')}
        self.assertEqual(stress_paths(graph, roots), [])


if __name__ == '__main__':
    unittest.main()
