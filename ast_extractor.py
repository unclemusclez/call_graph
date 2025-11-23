#!/usr/bin/env python3
"""
AST Document Symbols Extractor CLI Tool

This tool reads a codebase (folder) and extracts AST document symbols
with detailed scope-based organization - variables grouped by their functions/methods.
"""

import ast
import argparse
import os
import sys
import tokenize
from pathlib import Path
from typing import List, Dict, Any, Optional
from collections import defaultdict


class SymbolExtractor(ast.NodeVisitor):
    """AST visitor to extract document symbols with scope tracking."""
    
    def __init__(self, file_path: str, comments_map: Dict[int, str] = None):
        self.file_path = file_path
        self.classes = []
        self.functions = []
        self.module_variables = []
        self.module_constants = []
        self.imports = []
        self.comments_map = comments_map or {}  # Map line numbers to comments
        self.call_graph = defaultdict(list)
        
        # Scope tracking
        self.current_class = None
        self.current_function = None
        self.scope_stack = []  # Track nested scopes
    
    def visit_ClassDef(self, node):
        """Extract class definitions with full details."""
        decorators = [self._get_decorator_name(d) for d in node.decorator_list]
        bases = [self._get_name(base) for base in node.bases]
        
        class_info = {
            'name': node.name,
            'line': node.lineno,
            'col': node.col_offset,
            'end_line': self._get_end_line(node),
            'decorators': decorators,
            'bases': bases,
            'docstring': ast.get_docstring(node),
            'comment': self._get_comment_for_line(node.lineno),
            'class_variables': [],  # Class-level variables
            'methods': []
        }
        
        self.classes.append(class_info)
        old_class = self.current_class
        self.current_class = class_info
        self.scope_stack.append(('class', class_info))
        
        # Visit child nodes to extract methods and class variables
        self.generic_visit(node)
        
        self.scope_stack.pop()
        self.current_class = old_class
    
    def visit_FunctionDef(self, node):
        """Extract function and method definitions."""
        self._process_function(node, is_async=False)
    
    def visit_AsyncFunctionDef(self, node):
        """Extract async function and method definitions."""
        self._process_function(node, is_async=True)
    
    def _process_function(self, node, is_async=False):
        """Process a function or async function node with full details."""
        decorators = [self._get_decorator_name(d) for d in node.decorator_list]
        args = self._get_function_args(node.args)
        
        func_info = {
            'name': node.name,
            'line': node.lineno,
            'col': node.col_offset,
            'end_line': self._get_end_line(node),
            'decorators': decorators,
            'args': args,
            'returns': self._get_annotation(node.returns),
            'docstring': ast.get_docstring(node),
            'comment': self._get_comment_for_line(node.lineno),
            'is_async': is_async,
            'variables': [],  # Local variables
            'calls': [],  # Function calls
            'attributes': []  # Attribute accesses
        }
        
        old_function = self.current_function
        self.current_function = func_info
        self.scope_stack.append(('function', func_info))
        
        if self.current_class:
            func_info['class'] = self.current_class['name']
            self.current_class['methods'].append(func_info)
        else:
            self.functions.append(func_info)
        
        # Visit function body to extract variables, calls, etc.
        self.generic_visit(node)
        
        self.scope_stack.pop()
        self.current_function = old_function
    
    def visit_Assign(self, node):
        """Extract variable assignments with scope tracking."""
        for target in node.targets:
            if isinstance(target, ast.Name):
                var_info = {
                    'name': target.id,
                    'line': node.lineno,
                    'col': node.col_offset,
                    'value_preview': self._get_value_preview(node.value),
                    'value_type': self._get_value_type(node.value),
                    'comment': self._get_comment_for_line(node.lineno),
                    'is_constant': target.id.isupper() and '_' in target.id
                }
                
                # Add type annotation if available (for typed assignments)
                if hasattr(target, 'annotation') and target.annotation:
                    var_info['annotation'] = self._get_annotation(target.annotation)
                
                # Determine scope
                if self.current_function:
                    self.current_function['variables'].append(var_info)
                elif self.current_class:
                    self.current_class['class_variables'].append(var_info)
                else:
                    if var_info['is_constant']:
                        self.module_constants.append(var_info)
                    else:
                        self.module_variables.append(var_info)
        
        self.generic_visit(node)
    
    def visit_AnnAssign(self, node):
        """Extract annotated assignments (type hints)."""
        if isinstance(node.target, ast.Name):
            var_info = {
                'name': node.target.id,
                'line': node.lineno,
                'col': node.col_offset,
                'annotation': self._get_annotation(node.annotation),
                'value_preview': self._get_value_preview(node.value) if node.value else None,
                'value_type': self._get_value_type(node.value) if node.value else None,
                'comment': self._get_comment_for_line(node.lineno),
                'is_constant': node.target.id.isupper() and '_' in node.target.id
            }
            
            if self.current_function:
                self.current_function['variables'].append(var_info)
            elif self.current_class:
                self.current_class['class_variables'].append(var_info)
            else:
                if var_info['is_constant']:
                    self.module_constants.append(var_info)
                else:
                    self.module_variables.append(var_info)
        
        self.generic_visit(node)
    
    def visit_Call(self, node):
        """Extract function calls."""
        call_info = {
            'line': node.lineno,
            'col': node.col_offset,
            'function': self._get_call_name(node.func),
            'args_count': len(node.args),
            'keywords': [kw.arg for kw in node.keywords if kw.arg]
        }
        
        if self.current_function:
            self.current_function['calls'].append(call_info)
            self.call_graph[self.current_function['name']].append(call_info['function'])
        
        self.generic_visit(node)
    
    def visit_Attribute(self, node):
        """Extract attribute accesses."""
        attr_info = {
            'line': node.lineno,
            'col': node.col_offset,
            'attribute': node.attr,
            'object': self._get_name(node.value)
        }
        
        if self.current_function:
            self.current_function['attributes'].append(attr_info)
        
        self.generic_visit(node)
    
    def visit_Import(self, node):
        """Extract import statements."""
        for alias in node.names:
            self.imports.append({
                'module': alias.name,
                'alias': alias.asname,
                'line': node.lineno,
                'col': node.col_offset,
                'type': 'import'
            })
        self.generic_visit(node)
    
    def visit_ImportFrom(self, node):
        """Extract from-import statements."""
        module = node.module or ''
        for alias in node.names:
            self.imports.append({
                'module': module,
                'name': alias.name,
                'alias': alias.asname,
                'line': node.lineno,
                'col': node.col_offset,
                'type': 'from_import'
            })
        self.generic_visit(node)
    
    def _get_end_line(self, node):
        """Get the end line of a node."""
        if hasattr(node, 'end_lineno') and node.end_lineno:
            return node.end_lineno
        # Fallback: estimate based on body
        if hasattr(node, 'body') and node.body:
            return node.body[-1].lineno
        return node.lineno
    
    def _get_decorator_name(self, node):
        """Get decorator name from AST node."""
        if isinstance(node, ast.Name):
            return node.id
        elif isinstance(node, ast.Attribute):
            return f"{self._get_name(node.value)}.{node.attr}"
        elif isinstance(node, ast.Call):
            return self._get_decorator_name(node.func)
        return None
    
    def _get_name(self, node):
        """Get name from AST node."""
        if isinstance(node, ast.Name):
            return node.id
        elif isinstance(node, ast.Attribute):
            return f"{self._get_name(node.value)}.{node.attr}"
        return None
    
    def _get_call_name(self, node):
        """Get function name from call node."""
        if isinstance(node, ast.Name):
            return node.id
        elif isinstance(node, ast.Attribute):
            return f"{self._get_name(node.value)}.{node.attr}"
        return None
    
    def _get_function_args(self, args_node):
        """Extract function arguments with full details."""
        args = []
        
        # Positional arguments
        for arg in args_node.args:
            arg_info = {
                'name': arg.arg,
                'annotation': self._get_annotation(arg.annotation),
                'default': None,
                'line': arg.lineno if hasattr(arg, 'lineno') else None
            }
            args.append(arg_info)
        
        # Default values
        if args_node.defaults:
            num_defaults = len(args_node.defaults)
            for i, default in enumerate(args_node.defaults):
                idx = len(args) - num_defaults + i
                if idx >= 0:
                    args[idx]['default'] = self._get_value_preview(default)
        
        # *args
        if args_node.vararg:
            args.append({
                'name': f"*{args_node.vararg.arg}",
                'annotation': self._get_annotation(args_node.vararg.annotation),
                'default': None,
                'line': args_node.vararg.lineno if hasattr(args_node.vararg, 'lineno') else None
            })
        
        # **kwargs
        if args_node.kwarg:
            args.append({
                'name': f"**{args_node.kwarg.arg}",
                'annotation': self._get_annotation(args_node.kwarg.annotation),
                'default': None,
                'line': args_node.kwarg.lineno if hasattr(args_node.kwarg, 'lineno') else None
            })
        
        return args
    
    def _get_annotation(self, node):
        """Get type annotation from AST node."""
        if node is None:
            return None
        if isinstance(node, ast.Name):
            return node.id
        elif isinstance(node, ast.Constant):
            return str(node.value)
        elif isinstance(node, ast.Attribute):
            return f"{self._get_name(node.value)}.{node.attr}"
        elif isinstance(node, ast.Subscript):
            slice_str = self._get_subscript_slice(node.slice)
            return f"{self._get_name(node.value)}[{slice_str}]"
        elif isinstance(node, ast.Tuple):
            elts = [self._get_annotation(elt) for elt in node.elts]
            return f"({', '.join(elts)})"
        return None
    
    def _get_subscript_slice(self, node):
        """Get subscript slice representation."""
        if isinstance(node, ast.Name):
            return node.id
        elif isinstance(node, ast.Constant):
            return str(node.value)
        elif isinstance(node, ast.Tuple):
            elts = [self._get_subscript_slice(elt) for elt in node.elts]
            return f"({', '.join(elts)})"
        return "..."
    
    def _get_value_type(self, node):
        """Get the type of a value node."""
        if isinstance(node, ast.Constant):
            return type(node.value).__name__
        elif isinstance(node, ast.List):
            return 'list'
        elif isinstance(node, ast.Dict):
            return 'dict'
        elif isinstance(node, ast.Tuple):
            return 'tuple'
        elif isinstance(node, ast.Set):
            return 'set'
        elif isinstance(node, ast.Call):
            return 'call'
        elif isinstance(node, ast.Name):
            return 'name'
        elif isinstance(node, ast.Attribute):
            return 'attribute'
        return None
    
    def _get_value_preview(self, node, max_length=80):
        """Get a preview of a value for display."""
        if isinstance(node, ast.Constant):
            value = repr(node.value)
            return value[:max_length] + '...' if len(value) > max_length else value
        elif isinstance(node, ast.Name):
            return node.id
        elif isinstance(node, ast.Call):
            func_name = self._get_call_name(node.func)
            args_preview = f"{len(node.args)} args"
            return f"{func_name}({args_preview})"
        elif isinstance(node, ast.List):
            return f"[{len(node.elts)} items]"
        elif isinstance(node, ast.Dict):
            return f"{{{len(node.keys)} items}}"
        elif isinstance(node, ast.Tuple):
            return f"({len(node.elts)} items)"
        elif isinstance(node, ast.Attribute):
            return f"{self._get_name(node.value)}.{node.attr}"
        elif isinstance(node, ast.BinOp):
            return "binary_operation"
        elif isinstance(node, ast.Compare):
            return "comparison"
        return None
    
    def _get_comment_for_line(self, line_number: int) -> Optional[str]:
        """Get comment associated with a line number."""
        # Check the line itself and the line before
        comment = self.comments_map.get(line_number)
        if comment:
            return comment.strip()
        # Also check previous line for comments
        prev_comment = self.comments_map.get(line_number - 1)
        if prev_comment:
            return prev_comment.strip()
        return None


def extract_comments(file_path: str) -> Dict[int, str]:
    """Extract comments from a Python file, mapping line numbers to comment text."""
    comments = {}
    try:
        with open(file_path, 'rb') as f:
            tokens = tokenize.tokenize(f.readline)
            for token in tokens:
                if token.type == tokenize.COMMENT:
                    line_num = token.start[0]
                    comment_text = token.string.strip()
                    # Remove the # prefix
                    if comment_text.startswith('#'):
                        comment_text = comment_text[1:].strip()
                    if comment_text:
                        # If multiple comments on same line, combine them
                        if line_num in comments:
                            comments[line_num] += ' ' + comment_text
                        else:
                            comments[line_num] = comment_text
    except Exception:
        pass  # If tokenize fails, return empty dict
    return comments


def extract_symbols_from_file(file_path: str) -> Optional[Dict[str, Any]]:
    """Extract symbols from a single Python file."""
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read()
        
        # Extract comments first
        comments_map = extract_comments(file_path)
        
        tree = ast.parse(content, filename=file_path)
        extractor = SymbolExtractor(file_path, comments_map)
        extractor.visit(tree)
        
        return {
            'file': file_path,
            'classes': extractor.classes,
            'functions': extractor.functions,
            'module_variables': extractor.module_variables,
            'module_constants': extractor.module_constants,
            'imports': extractor.imports,
            'call_graph': extractor.call_graph
        }
    except SyntaxError as e:
        print(f"Syntax error in {file_path}: {e}", file=sys.stderr)
        return None
    except Exception as e:
        print(f"Error processing {file_path}: {e}", file=sys.stderr)
        return None


def find_python_files(directory: str) -> List[str]:
    """Find all Python files in a directory recursively."""
    python_files = []
    directory_path = Path(directory)
    
    if not directory_path.exists():
        print(f"Error: Directory '{directory}' does not exist", file=sys.stderr)
        return []
    
    if not directory_path.is_dir():
        print(f"Error: '{directory}' is not a directory", file=sys.stderr)
        return []
    
    # Common directories to ignore
    ignore_dirs = {'.git', '__pycache__', '.venv', 'venv', 'env', 'node_modules', '.pytest_cache', '.mypy_cache'}
    
    for root, dirs, files in os.walk(directory):
        # Filter out ignored directories
        dirs[:] = [d for d in dirs if d not in ignore_dirs]
        
        for file in files:
            if file.endswith('.py'):
                python_files.append(os.path.join(root, file))
    
    return sorted(python_files)


def format_symbols_output(results: List[Dict[str, Any]], output_format: str = 'text'):
    if output_format == 'dot':
        print("digraph call_graph {")
        for result in results:
            if 'call_graph' in result:
                for caller, callees in result['call_graph'].items():
                    for callee in callees:
                        print(f'  "{caller}" -> "{callee}";')
        print("}")
        return
    """Format and output the extracted symbols in scope-based organization."""
    if output_format == 'text':
        for result in results:
            if result is None:
                continue
            
            print(f"\n{'='*80}")
            print(f"File: {result['file']}")
            print(f"{'='*80}")
            
            # Imports first
            if result['imports']:
                print(f"\n[Imports] ({len(result['imports'])}):")
                import_groups = defaultdict(list)
                regular_imports = []
                
                for imp in result['imports']:
                    if imp['type'] == 'from_import' and imp.get('name'):
                        if imp['module']:
                            import_groups[imp['module']].append(imp)
                        else:
                            import_groups[''].append(imp)
                    else:
                        regular_imports.append(imp)
                
                # Handle from-imports
                for module, imports in sorted(import_groups.items()):
                    if module:
                        names = []
                        for imp in imports:
                            name = imp.get('name', '')
                            alias = imp.get('alias', '')
                            names.append(alias if alias else name)
                        print(f"  from {module} import {', '.join(names)}")
                
                # Handle regular imports
                for imp in regular_imports:
                    module = imp.get('module', '')
                    alias = imp.get('alias', '')
                    alias_str = f" as {alias}" if alias else ""
                    print(f"  import {module}{alias_str}")
            
            # Module-level constants
            if result['module_constants']:
                print(f"\n[Module Constants] ({len(result['module_constants'])}):")
                for const in result['module_constants']:
                    value_str = f" = {const['value_preview']}" if const['value_preview'] else ""
                    type_str = f"  # {const['value_type']}" if const.get('value_type') else ""
                    print(f"  {const['name']}{value_str} (line {const['line']}){type_str}")
            
            # Module-level variables
            if result['module_variables']:
                print(f"\n[Module Variables] ({len(result['module_variables'])}):")
                for var in result['module_variables']:
                    value_str = f" = {var['value_preview']}" if var['value_preview'] else ""
                    type_str = f": {var['annotation']}" if var.get('annotation') else ""
                    value_type_str = f"  # {var['value_type']}" if var.get('value_type') else ""
                    print(f"  {var['name']}{type_str}{value_str} (line {var['line']}){value_type_str}")
            
            # Classes with their methods and variables
            if result['classes']:
                print(f"\n[Classes] ({len(result['classes'])}):")
                for cls in result['classes']:
                    bases_str = f"({', '.join(cls['bases'])})" if cls['bases'] else ""
                    decorators_str = f"[{', '.join(cls['decorators'])}] " if cls['decorators'] else ""
                    print(f"\n  {decorators_str}class {cls['name']}{bases_str}")
                    print(f"    Location: lines {cls['line']}-{cls['end_line']}")
                    
                    if cls['docstring']:
                        doc_lines = cls['docstring'].split('\n')
                        print(f"    Docstring: {doc_lines[0]}")
                        if len(doc_lines) > 1:
                            print(f"      {doc_lines[1][:70]}...")
                    
                    # Class variables
                    if cls['class_variables']:
                        print(f"    [Class Variables] ({len(cls['class_variables'])}):")
                        for var in cls['class_variables']:
                            value_str = f" = {var['value_preview']}" if var['value_preview'] else ""
                            type_str = f": {var['annotation']}" if var.get('annotation') else ""
                            print(f"      {var['name']}{type_str}{value_str} (line {var['line']})")
                    
                    # Methods
                    if cls['methods']:
                        print(f"    [Methods] ({len(cls['methods'])}):")
                        for method in cls['methods']:
                            _print_function_details(method, indent="      ")
            
            # Standalone functions
            if result['functions']:
                print(f"\n[Functions] ({len(result['functions'])}):")
                for func in result['functions']:
                    _print_function_details(func, indent="  ")
    
    elif output_format == 'json':
        import json
        output = {}
        for result in results:
            if result is None:
                continue
            
            file_path = result['file']
            file_data = {
                'classes': [],
                'modules': {
                    'imports': [],
                    'variables': [],
                    'constants': []
                },
                'functions': []
            }
            
            # Process classes with their methods
            for cls in result['classes']:
                class_data = {
                    'name': cls['name'],
                    'line': cls['line'],
                    'end_line': cls['end_line'],
                    'decorators': cls['decorators'],
                    'bases': cls['bases'],
                    'docstring': cls['docstring'],
                    'class_variables': [
                        {
                            'name': var['name'],
                            'line': var['line'],
                            'value_preview': var.get('value_preview'),
                            'value_type': var.get('value_type'),
                            'annotation': var.get('annotation')
                        }
                        for var in cls['class_variables']
                    ],
                    'methods': []
                }
                
                # Process methods with their variables
                for method in cls['methods']:
                    method_data = {
                        'name': method['name'],
                        'line': method['line'],
                        'end_line': method['end_line'],
                        'decorators': method['decorators'],
                        'is_async': method['is_async'],
                        'docstring': method['docstring'],
                        'returns': method['returns'],
                        'arguments': [
                            {
                                'name': arg['name'],
                                'line': arg.get('line'),
                                'annotation': arg.get('annotation'),
                                'default': arg.get('default')
                            }
                            for arg in method['args']
                        ],
                        'variables': [
                            {
                                'name': var['name'],
                                'line': var['line'],
                                'value_preview': var.get('value_preview'),
                                'value_type': var.get('value_type'),
                                'annotation': var.get('annotation')
                            }
                            for var in method['variables']
                        ],
                        'calls': [
                            {
                                'function': call['function'],
                                'line': call['line'],
                                'args_count': call['args_count'],
                                'keywords': call['keywords']
                            }
                            for call in method['calls']
                        ],
                        'attributes': [
                            {
                                'object': attr['object'],
                                'attribute': attr['attribute'],
                                'line': attr['line']
                            }
                            for attr in method['attributes']
                        ]
                    }
                    class_data['methods'].append(method_data)
                
                file_data['classes'].append(class_data)
            
            # Process module-level imports
            for imp in result['imports']:
                import_data = {
                    'line': imp['line'],
                    'type': imp['type']
                }
                if imp['type'] == 'from_import':
                    import_data['module'] = imp['module']
                    import_data['name'] = imp.get('name')
                    import_data['alias'] = imp.get('alias')
                else:
                    import_data['module'] = imp['module']
                    import_data['alias'] = imp.get('alias')
                file_data['modules']['imports'].append(import_data)
            
            # Process module-level variables
            for var in result['module_variables']:
                file_data['modules']['variables'].append({
                    'name': var['name'],
                    'line': var['line'],
                    'value_preview': var.get('value_preview'),
                    'value_type': var.get('value_type'),
                    'annotation': var.get('annotation')
                })
            
            # Process module-level constants
            for const in result['module_constants']:
                file_data['modules']['constants'].append({
                    'name': const['name'],
                    'line': const['line'],
                    'value_preview': const.get('value_preview'),
                    'value_type': const.get('value_type')
                })
            
            # Process standalone functions
            for func in result['functions']:
                func_data = {
                    'name': func['name'],
                    'line': func['line'],
                    'end_line': func['end_line'],
                    'decorators': func['decorators'],
                    'is_async': func['is_async'],
                    'docstring': func['docstring'],
                    'returns': func['returns'],
                    'arguments': [
                        {
                            'name': arg['name'],
                            'line': arg.get('line'),
                            'annotation': arg.get('annotation'),
                            'default': arg.get('default')
                        }
                        for arg in func['args']
                    ],
                    'variables': [
                        {
                            'name': var['name'],
                            'line': var['line'],
                            'value_preview': var.get('value_preview'),
                            'value_type': var.get('value_type'),
                            'annotation': var.get('annotation')
                        }
                        for var in func['variables']
                    ],
                    'calls': [
                        {
                            'function': call['function'],
                            'line': call['line'],
                            'args_count': call['args_count'],
                            'keywords': call['keywords']
                        }
                        for call in func['calls']
                    ],
                    'attributes': [
                        {
                            'object': attr['object'],
                            'attribute': attr['attribute'],
                            'line': attr['line']
                        }
                        for attr in func['attributes']
                    ]
                }
                file_data['functions'].append(func_data)
            
            output[file_path] = file_data
        
        print(json.dumps(output, indent=2, default=str))


def _print_function_details(func, indent="  "):
    """Print detailed function information."""
    args_str = ', '.join([_format_arg(arg) for arg in func['args']])
    decorators_str = f"[{', '.join(func['decorators'])}] " if func['decorators'] else ""
    async_str = "async " if func['is_async'] else ""
    return_str = f" -> {func['returns']}" if func['returns'] else ""
    
    print(f"{indent}{decorators_str}{async_str}def {func['name']}({args_str}){return_str}")
    print(f"{indent}  Location: lines {func['line']}-{func['end_line']}")
    
    if func['docstring']:
        doc_lines = func['docstring'].split('\n')
        print(f"{indent}  Docstring: {doc_lines[0]}")
        if len(doc_lines) > 1:
            print(f"{indent}    {doc_lines[1][:70]}...")
    
    # Arguments details
    if func['args']:
        print(f"{indent}  [Arguments] ({len(func['args'])}):")
        for arg in func['args']:
            arg_str = _format_arg(arg, detailed=True)
            print(f"{indent}    {arg_str}")
    
    # Local variables
    if func['variables']:
        print(f"{indent}  [Local Variables] ({len(func['variables'])}):")
        for var in func['variables']:
            value_str = f" = {var['value_preview']}" if var['value_preview'] else ""
            type_str = f": {var['annotation']}" if var.get('annotation') else ""
            value_type_str = f"  # {var['value_type']}" if var.get('value_type') else ""
            print(f"{indent}    {var['name']}{type_str}{value_str} (line {var['line']}){value_type_str}")
    
    # Function calls
    if func['calls']:
        print(f"{indent}  [Function Calls] ({len(func['calls'])}):")
        for call in func['calls'][:10]:  # Limit to first 10
            args_str = f"{call['args_count']} args"
            keywords_str = f", keywords: {', '.join(call['keywords'])}" if call['keywords'] else ""
            print(f"{indent}    {call['function']}({args_str}{keywords_str}) (line {call['line']})")
        if len(func['calls']) > 10:
            print(f"{indent}    ... and {len(func['calls']) - 10} more calls")
    
    # Attribute accesses (limited)
    if func['attributes']:
        unique_attrs = {}
        for attr in func['attributes'][:15]:  # Limit to first 15
            key = f"{attr['object']}.{attr['attribute']}"
            if key not in unique_attrs:
                unique_attrs[key] = attr
        if unique_attrs:
            print(f"{indent}  [Attribute Accesses] ({len(unique_attrs)}):")
            for attr in list(unique_attrs.values())[:10]:
                print(f"{indent}    {attr['object']}.{attr['attribute']} (line {attr['line']})")


def _format_arg(arg, detailed=False):
    """Format function argument for display."""
    if detailed:
        type_str = f": {arg['annotation']}" if arg['annotation'] else ""
        default_str = f" = {arg['default']}" if arg['default'] else ""
        line_str = f" (line {arg['line']})" if arg.get('line') else ""
        return f"{arg['name']}{type_str}{default_str}{line_str}"
    else:
        type_str = f": {arg['annotation']}" if arg['annotation'] else ""
        default_str = f" = {arg['default']}" if arg['default'] else ""
        return f"{arg['name']}{type_str}{default_str}"


def _print_function_details(func, indent="  "):
    """Print detailed function information."""
    args_str = ', '.join([_format_arg(arg) for arg in func['args']])
    decorators_str = f"[{', '.join(func['decorators'])}] " if func['decorators'] else ""
    async_str = "async " if func['is_async'] else ""
    return_str = f" -> {func['returns']}" if func['returns'] else ""
    
    print(f"{indent}{decorators_str}{async_str}def {func['name']}({args_str}){return_str}")
    print(f"{indent}  Location: lines {func['line']}-{func['end_line']}")
    
    if func['docstring']:
        doc_lines = func['docstring'].split('\n')
        print(f"{indent}  Docstring: {doc_lines[0]}")
        if len(doc_lines) > 1:
            print(f"{indent}    {doc_lines[1][:70]}...")
    
    # Arguments details
    if func['args']:
        print(f"{indent}  [Arguments] ({len(func['args'])}):")
        for arg in func['args']:
            arg_str = _format_arg(arg, detailed=True)
            print(f"{indent}    {arg_str}")
    
    # Local variables
    if func['variables']:
        print(f"{indent}  [Local Variables] ({len(func['variables'])}):")
        for var in func['variables']:
            value_str = f" = {var['value_preview']}" if var['value_preview'] else ""
            type_str = f": {var['annotation']}" if var.get('annotation') else ""
            value_type_str = f"  # {var['value_type']}" if var.get('value_type') else ""
            print(f"{indent}    {var['name']}{type_str}{value_str} (line {var['line']}){value_type_str}")
    
    # Function calls
    if func['calls']:
        print(f"{indent}  [Function Calls] ({len(func['calls'])}):")
        for call in func['calls'][:10]:  # Limit to first 10
            args_str = f"{call['args_count']} args"
            keywords_str = f", keywords: {', '.join(call['keywords'])}" if call['keywords'] else ""
            print(f"{indent}    {call['function']}({args_str}{keywords_str}) (line {call['line']})")
        if len(func['calls']) > 10:
            print(f"{indent}    ... and {len(func['calls']) - 10} more calls")
    
    # Attribute accesses (limited)
    if func['attributes']:
        unique_attrs = {}
        for attr in func['attributes'][:15]:  # Limit to first 15
            key = f"{attr['object']}.{attr['attribute']}"
            if key not in unique_attrs:
                unique_attrs[key] = attr
        if unique_attrs:
            print(f"{indent}  [Attribute Accesses] ({len(unique_attrs)}):")
            for attr in list(unique_attrs.values())[:10]:
                print(f"{indent}    {attr['object']}.{attr['attribute']} (line {attr['line']})")


def _format_arg(arg, detailed=False):
    """Format function argument for display."""
    if detailed:
        type_str = f": {arg['annotation']}" if arg['annotation'] else ""
        default_str = f" = {arg['default']}" if arg['default'] else ""
        line_str = f" (line {arg['line']})" if arg.get('line') else ""
        return f"{arg['name']}{type_str}{default_str}{line_str}"
    else:
        type_str = f": {arg['annotation']}" if arg['annotation'] else ""
        default_str = f" = {arg['default']}" if arg['default'] else ""
        return f"{arg['name']}{type_str}{default_str}"


def main():
    """Main CLI entry point."""
    parser = argparse.ArgumentParser(
        description='Extract AST document symbols from a Python codebase with scope-based organization',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python ast_extractor.py ./src
  python ast_extractor.py ./myproject --format json
  python ast_extractor.py ./codebase --output symbols.txt
        """
    )
    
    parser.add_argument(
        'directory',
        type=str,
        help='Directory path to analyze'
    )
    
    parser.add_argument(
        '--format',
        choices=['text', 'json', 'dot'],
        default='text',
        help='Output format (default: text)'
    )
    
    parser.add_argument(
        '--output',
        type=str,
        help='Output file path (default: stdout)'
    )
    
    args = parser.parse_args()
    
    # Auto-detect format from output file extension
    if args.output and args.format == 'text':
        if args.output.endswith('.json'):
            args.format = 'json'
    
    # Find all Python files
    python_files = find_python_files(args.directory)
    
    if not python_files:
        print(f"No Python files found in '{args.directory}'", file=sys.stderr)
        sys.exit(1)
    
    print(f"Found {len(python_files)} Python file(s) to analyze...", file=sys.stderr)
    
    # Extract symbols from all files
    results = []
    for file_path in python_files:
        result = extract_symbols_from_file(file_path)
        if result:
            results.append(result)
    
    # Format and output
    if args.output:
        # For JSON format, write directly to file (not via stdout capture)
        if args.format == 'json':
            import json
            output = {}
            for result in results:
                if result is None:
                    continue
                
                file_path = result['file']
                file_data = {
                    'classes': [],
                    'modules': {
                        'imports': [],
                        'variables': [],
                        'constants': []
                    },
                    'functions': []
                }
                
                # Process classes with their methods
                for cls in result['classes']:
                    class_data = {
                        'name': cls['name'],
                        'line': cls['line'],
                        'end_line': cls['end_line'],
                        'decorators': cls['decorators'],
                        'bases': cls['bases'],
                        'docstring': cls['docstring'],
                        'comment': cls.get('comment'),
                        'class_variables': [
                            {
                                'name': var['name'],
                                'line': var['line'],
                                'value_preview': var.get('value_preview'),
                                'value_type': var.get('value_type'),
                                'annotation': var.get('annotation'),
                                'comment': var.get('comment')
                            }
                            for var in cls['class_variables']
                        ],
                        'methods': []
                    }
                    
                    # Process methods with their variables
                    for method in cls['methods']:
                        method_data = {
                            'name': method['name'],
                            'line': method['line'],
                            'end_line': method['end_line'],
                            'decorators': method['decorators'],
                            'is_async': method['is_async'],
                            'docstring': method['docstring'],
                            'comment': method.get('comment'),
                            'returns': method['returns'],
                            'arguments': [
                                {
                                    'name': arg['name'],
                                    'line': arg.get('line'),
                                    'annotation': arg.get('annotation'),
                                    'default': arg.get('default')
                                }
                                for arg in method['args']
                            ],
                            'variables': [
                                {
                                    'name': var['name'],
                                    'line': var['line'],
                                    'value_preview': var.get('value_preview'),
                                    'value_type': var.get('value_type'),
                                    'annotation': var.get('annotation'),
                                    'comment': var.get('comment')
                                }
                                for var in method['variables']
                            ],
                            'calls': [
                                {
                                    'function': call['function'],
                                    'line': call['line'],
                                    'args_count': call['args_count'],
                                    'keywords': call['keywords']
                                }
                                for call in method['calls']
                            ],
                            'attributes': [
                                {
                                    'object': attr['object'],
                                    'attribute': attr['attribute'],
                                    'line': attr['line']
                                }
                                for attr in method['attributes']
                            ]
                        }
                        class_data['methods'].append(method_data)
                    
                    file_data['classes'].append(class_data)
                
                # Process module-level imports
                for imp in result['imports']:
                    import_data = {
                        'line': imp['line'],
                        'type': imp['type']
                    }
                    if imp['type'] == 'from_import':
                        import_data['module'] = imp['module']
                        import_data['name'] = imp.get('name')
                        import_data['alias'] = imp.get('alias')
                    else:
                        import_data['module'] = imp['module']
                        import_data['alias'] = imp.get('alias')
                    file_data['modules']['imports'].append(import_data)
                
                # Process module-level variables
                for var in result['module_variables']:
                    file_data['modules']['variables'].append({
                        'name': var['name'],
                        'line': var['line'],
                        'value_preview': var.get('value_preview'),
                        'value_type': var.get('value_type'),
                        'annotation': var.get('annotation'),
                        'comment': var.get('comment')
                    })
                
                # Process module-level constants
                for const in result['module_constants']:
                    file_data['modules']['constants'].append({
                        'name': const['name'],
                        'line': const['line'],
                        'value_preview': const.get('value_preview'),
                        'value_type': const.get('value_type'),
                        'comment': const.get('comment')
                    })
                
                # Process standalone functions
                for func in result['functions']:
                    func_data = {
                        'name': func['name'],
                        'line': func['line'],
                        'end_line': func['end_line'],
                        'decorators': func['decorators'],
                        'is_async': func['is_async'],
                        'docstring': func['docstring'],
                        'comment': func.get('comment'),
                        'returns': func['returns'],
                        'arguments': [
                            {
                                'name': arg['name'],
                                'line': arg.get('line'),
                                'annotation': arg.get('annotation'),
                                'default': arg.get('default')
                            }
                            for arg in func['args']
                        ],
                        'variables': [
                            {
                                'name': var['name'],
                                'line': var['line'],
                                'value_preview': var.get('value_preview'),
                                'value_type': var.get('value_type'),
                                'annotation': var.get('annotation'),
                                'comment': var.get('comment')
                            }
                            for var in func['variables']
                        ],
                        'calls': [
                            {
                                'function': call['function'],
                                'line': call['line'],
                                'args_count': call['args_count'],
                                'keywords': call['keywords']
                            }
                            for call in func['calls']
                        ],
                        'attributes': [
                            {
                                'object': attr['object'],
                                'attribute': attr['attribute'],
                                'line': attr['line']
                            }
                            for attr in func['attributes']
                        ]
                    }
                    file_data['functions'].append(func_data)
                
                output[file_path] = file_data
            
            # Write JSON directly to file
            with open(args.output, 'w', encoding='utf-8') as f:
                json.dump(output, f, indent=2, default=str, ensure_ascii=False)
            print(f"Output written to {args.output}", file=sys.stderr)
        else:
            # For text format, capture stdout
            import io
            old_stdout = sys.stdout
            sys.stdout = buffer = io.StringIO()
            format_symbols_output(results, args.format)
            output_text = buffer.getvalue()
            sys.stdout = old_stdout
            
            # Write to file
            with open(args.output, 'w', encoding='utf-8') as f:
                f.write(output_text)
            print(f"Output written to {args.output}", file=sys.stderr)
    else:
        format_symbols_output(results, args.format)


if __name__ == '__main__':
    main()
