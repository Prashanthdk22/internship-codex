import tkinter as tk
from tkinter import ttk, messagebox
import numpy as np
import traceback


def parse_matrix(text: str):
    """Parse matrix text into a numpy array.
    Accepts rows split by newlines, columns split by spaces or commas.
    """
    try:
        lines = [line.strip() for line in text.strip().splitlines() if line.strip()]
        if not lines:
            return None
        rows = []
        for ln in lines:
            
            parts = [p for p in ln.replace(',', ' ').split() if p]
            row = [float(p) for p in parts]
            rows.append(row)
       
        col_count = len(rows[0])
        for r in rows:
            if len(r) != col_count:
                raise ValueError("All rows must have the same number of columns")
        return np.array(rows)
    except Exception as e:
        raise


class MatrixToolApp:
    def __init__(self, root):
        self.root = root
        root.title("Matrix Operations Tool")
        root.geometry("900x600")

        main = ttk.Frame(root, padding=10)
        main.pack(fill=tk.BOTH, expand=True)

        
        input_frame = ttk.LabelFrame(main, text="Input Matrices")
        input_frame.pack(fill=tk.X, padx=4, pady=4)

        left = ttk.Frame(input_frame)
        left.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=4, pady=4)
        ttk.Label(left, text="Matrix A (rows newline; cols space/comma):").pack(anchor=tk.W)
        self.text_a = tk.Text(left, height=8)
        self.text_a.pack(fill=tk.BOTH, expand=True)

        mid = ttk.Frame(input_frame, width=10)
        mid.pack(side=tk.LEFT, padx=6)

        right = ttk.Frame(input_frame)
        right.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=4, pady=4)
        ttk.Label(right, text="Matrix B (optional for some ops):").pack(anchor=tk.W)
        self.text_b = tk.Text(right, height=8)
        self.text_b.pack(fill=tk.BOTH, expand=True)

        
        op_frame = ttk.LabelFrame(main, text="Operation")
        op_frame.pack(fill=tk.X, padx=4, pady=6)

        ops = [
            "Addition (A + B)",
            "Subtraction (A - B)",
            "Multiplication (A @ B)",
            "Transpose A",
            "Transpose B",
            "Determinant A",
            "Determinant B",
        ]
        self.op_var = tk.StringVar(value=ops[0])
        ttk.Label(op_frame, text="Choose operation:").pack(side=tk.LEFT, padx=4)
        self.op_combo = ttk.Combobox(op_frame, values=ops, state='readonly', textvariable=self.op_var, width=30)
        self.op_combo.pack(side=tk.LEFT, padx=4)

        ttk.Button(op_frame, text="Compute", command=self.compute).pack(side=tk.LEFT, padx=6)
        ttk.Button(op_frame, text="Clear", command=self.clear_all).pack(side=tk.LEFT, padx=6)
        ttk.Button(op_frame, text="Example Matrices", command=self.load_example).pack(side=tk.LEFT, padx=6)

        
        out_frame = ttk.LabelFrame(main, text="Result / Messages")
        out_frame.pack(fill=tk.BOTH, expand=True, padx=4, pady=6)

        
        left_out = ttk.Frame(out_frame)
        left_out.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=4, pady=4)
        ttk.Label(left_out, text="Result:").pack(anchor=tk.W)
        self.result_tree = ttk.Treeview(left_out)
        self.result_tree.pack(fill=tk.BOTH, expand=True)

        
        right_out = ttk.Frame(out_frame, width=300)
        right_out.pack(side=tk.LEFT, fill=tk.BOTH, expand=False, padx=4, pady=4)
        ttk.Label(right_out, text="Log / Messages:").pack(anchor=tk.W)
        self.log = tk.Text(right_out, width=40)
        self.log.pack(fill=tk.BOTH, expand=True)

        
        self.status_var = tk.StringVar(value="Ready")
        status = ttk.Label(root, textvariable=self.status_var, relief=tk.SUNKEN, anchor=tk.W)
        status.pack(fill=tk.X, side=tk.BOTTOM)

    def set_status(self, msg: str):
        self.status_var.set(msg)

    def append_log(self, msg: str):
        self.log.insert(tk.END, msg + "\n")
        self.log.see(tk.END)

    def clear_tree(self):
        
        for col in self.result_tree.get_children():
            self.result_tree.delete(col)
        self.result_tree.config(columns=())
        self.result_tree['show'] = ''

    def show_matrix_in_tree(self, mat: np.ndarray):
        self.clear_tree()
        if mat is None:
            return
        arr = np.array(mat)
        if arr.ndim == 0:
            
            self.result_tree['columns'] = ('value',)
            self.result_tree.heading('value', text='Value')
            self.result_tree.insert('', 'end', values=(str(arr),))
            return
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        rows, cols = arr.shape
        cols_ids = [f'c{i}' for i in range(cols)]
        self.result_tree['columns'] = cols_ids
        self.result_tree['show'] = 'headings'
        for i, cid in enumerate(cols_ids):
            self.result_tree.heading(cid, text=f'Col {i}')
            self.result_tree.column(cid, width=80, anchor='center')
        for r in range(rows):
            rowvals = [self._format_num(arr[r, c]) for c in range(cols)]
            self.result_tree.insert('', 'end', values=rowvals)

    def _format_num(self, x):
        if abs(x - int(x)) < 1e-9:
            return str(int(round(x)))
        else:
            return f"{x:.6g}"

    def compute(self):
        self.log.delete('1.0', tk.END)
        op = self.op_var.get()
        self.set_status('Computing...')
        try:
            a_text = self.text_a.get('1.0', tk.END)
            b_text = self.text_b.get('1.0', tk.END)
            A = parse_matrix(a_text) if a_text.strip() else None
            B = parse_matrix(b_text) if b_text.strip() else None

            self.append_log(f'Parsed A: {None if A is None else A.shape}')
            self.append_log(f'Parsed B: {None if B is None else B.shape}')

            result = None

            if op == 'Addition (A + B)':
                if A is None or B is None:
                    raise ValueError('Both A and B are required for addition')
                if A.shape != B.shape:
                    raise ValueError('Matrices must have the same shape for addition')
                result = A + B

            elif op == 'Subtraction (A - B)':
                if A is None or B is None:
                    raise ValueError('Both A and B are required for subtraction')
                if A.shape != B.shape:
                    raise ValueError('Matrices must have the same shape for subtraction')
                result = A - B

            elif op == 'Multiplication (A @ B)':
                if A is None or B is None:
                    raise ValueError('Both A and B are required for multiplication')
                if A.shape[1] != B.shape[0]:
                    raise ValueError(f'Inner dimensions must match: A.cols={A.shape[1]} != B.rows={B.shape[0]}')
                result = A @ B

            elif op == 'Transpose A':
                if A is None:
                    raise ValueError('Matrix A is required for transpose')
                result = A.T

            elif op == 'Transpose B':
                if B is None:
                    raise ValueError('Matrix B is required for transpose')
                result = B.T

            elif op == 'Determinant A':
                if A is None:
                    raise ValueError('Matrix A is required for determinant')
                if A.shape[0] != A.shape[1]:
                    raise ValueError('Determinant defined only for square matrices')
                det = float(np.linalg.det(A))
                result = np.array(det)  # scalar
                self.append_log(f'Determinant computed: {det}')

            elif op == 'Determinant B':
                if B is None:
                    raise ValueError('Matrix B is required for determinant')
                if B.shape[0] != B.shape[1]:
                    raise ValueError('Determinant defined only for square matrices')
                det = float(np.linalg.det(B))
                result = np.array(det)
                self.append_log(f'Determinant computed: {det}')

            else:
                raise ValueError('Unsupported operation')

            # show result
            self.show_matrix_in_tree(result)
            self.append_log('Operation successful')
            self.set_status('Done')

        except Exception as e:
            self.append_log('Error: ' + str(e))
            tb = traceback.format_exc()
            self.append_log(tb)
            messagebox.showerror('Error', str(e))
            self.set_status('Error')

    def clear_all(self):
        self.text_a.delete('1.0', tk.END)
        self.text_b.delete('1.0', tk.END)
        self.clear_tree()
        self.log.delete('1.0', tk.END)
        self.set_status('Cleared')

    def load_example(self):
        a = """1 2 3
4 5 6
"""
        b = """7 8
9 10
11 12
"""
        self.text_a.delete('1.0', tk.END)
        self.text_b.delete('1.0', tk.END)
        self.text_a.insert('1.0', a)
        self.text_b.insert('1.0', b)
        self.set_status('Loaded example matrices')


if __name__ == '__main__':
    root = tk.Tk()
    app = MatrixToolApp(root)
    root.mainloop()
