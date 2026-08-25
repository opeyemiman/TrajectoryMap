#!/usr/bin/env python3
"""
XYZ Trajectory Map v6
-----------------------
- All previous features.
- Statistics tab now works for ALL input types (XY, TSH, TXY).
- Computes speed, acceleration, distance, heading (if available).
- Summary stats (min, max, mean, std).
- Export full stats CSV.
- Plot metrics (speed, accel, distance vs time/index).
"""

import os
import re
import tkinter as tk
from tkinter import ttk, filedialog, messagebox, scrolledtext, colorchooser
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.colors import Normalize
import matplotlib.image as mpimg

# ---------- Colormaps ----------
CMAPS = {
    "Viridis": "viridis",
    "Plasma": "plasma",
    "Inferno": "inferno",
    "Jet": "jet",
    "RdBu": "RdBu",
    "Spectral": "Spectral",
}

class TrajectoryApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("XYZ Trajectory Map v6")
        self.geometry("1400x850")
        self.resizable(True, True)

        # Shared data
        self.bg_image = None
        self.img_xmin = tk.DoubleVar(value=0.0)
        self.img_xmax = tk.DoubleVar(value=100.0)
        self.img_ymin = tk.DoubleVar(value=0.0)
        self.img_ymax = tk.DoubleVar(value=100.0)

        # Trajectory data
        self.traj_type = None   # 'xy', 'tsh', 'txy', or None
        self.t_x = None
        self.t_y = None
        self.t_time = None
        self.t_speed = None
        self.t_steering = None
        self.data_source = None  # 'csv' or 'manual'

        # Statistics
        self.stats_df = None
        self.stats_summary = None

        # Figure
        self.fig = plt.Figure(figsize=(8, 6), dpi=100)
        self.ax = self.fig.add_subplot(111)
        self.canvas = None
        self.t_colorbar = None

        self.current_tab = "data"

        self.create_menu()
        self.build_gui()
        self.plot_initial_guide()
        self.show_coordinate_info()

    # ---------- Menu ----------
    def create_menu(self):
        menubar = tk.Menu(self)
        self.config(menu=menubar)

        file_menu = tk.Menu(menubar, tearoff=0)
        menubar.add_cascade(label="File", menu=file_menu)
        file_menu.add_command(label="Save Figure", command=self.save_figure)
        file_menu.add_separator()
        file_menu.add_command(label="Exit", command=self.quit)

        help_menu = tk.Menu(menubar, tearoff=0)
        menubar.add_cascade(label="Help", menu=help_menu)
        help_menu.add_command(label="How to Use", command=self.show_help)
        help_menu.add_command(label="About", command=self.show_about)

    # ---------- Help ----------
    def show_help(self):
        win = tk.Toplevel(self)
        win.title("How to Use – XYZ Trajectory Map v6")
        win.geometry("800x700")
        text = scrolledtext.ScrolledText(win, wrap=tk.WORD, font=("Arial", 10))
        text.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        instructions = """
📘 XYZ TRAJECTORY MAP v6 – HELP

1. COORDINATE SYSTEM & ANGLE CONVENTION
   -------------------------------------
   • X axis: horizontal (positive to the right).
   • Y axis: vertical (positive upward).
   • Heading angle is measured in DEGREES from the positive X axis,
     counter‑clockwise positive.

2. DATA INPUT – THREE MODES
   --------------------------
   A) XY Direct: columns [x, y]
   B) Time‑Speed‑Steering: columns [time, speed, steering_angle]
   C) Time‑X‑Y: columns [time, x, y]

   Manual input: comma‑separated or linspace(start,stop,num).

3. INTEGRATION DIRECTION (for T-S-Steering)
   -----------------------------------------
   • Forward / Inverse – uses |dt|, sign set by user.

4. STATISTICS TAB – WORKS FOR ALL DATA TYPES
   ------------------------------------------
   • Computes speed, acceleration, cumulative distance.
   • If time is available, uses real time; otherwise uses index as time.
   • Summary stats (min, max, mean, std).
   • Export CSV and plot metrics.

5. SAVE FIGURE & CLEAR DATA
   ---------------------------
   • File → Save Figure.
   • Use "Clear" buttons to remove data.
        """
        text.insert(tk.END, instructions)
        text.config(state=tk.DISABLED)

    def show_about(self):
        messagebox.showinfo("About", "XYZ Trajectory Map v6\nBuilt with Tkinter, Matplotlib, SciPy.")

    # ---------- GUI ----------
    def build_gui(self):
        main_frame = ttk.Frame(self)
        main_frame.pack(fill=tk.BOTH, expand=True)

        left_frame = ttk.Frame(main_frame, width=450)
        left_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=False, padx=5, pady=5)

        notebook = ttk.Notebook(left_frame)
        notebook.pack(fill=tk.BOTH, expand=True)

        data_frame = ttk.Frame(notebook)
        notebook.add(data_frame, text="Data")
        self.build_data_tab(data_frame)

        traj_frame = ttk.Frame(notebook)
        notebook.add(traj_frame, text="Trajectory")
        self.build_trajectory_tab(traj_frame)

        stats_frame = ttk.Frame(notebook)
        notebook.add(stats_frame, text="Statistics")
        self.build_stats_tab(stats_frame)

        canvas_frame = ttk.Frame(main_frame)
        canvas_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=5, pady=5)

        self.canvas = FigureCanvasTkAgg(self.fig, master=canvas_frame)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        toolbar = NavigationToolbar2Tk(self.canvas, canvas_frame)
        toolbar.update()

        self.status_var = tk.StringVar(value="Ready")
        status_bar = ttk.Label(self, textvariable=self.status_var, relief=tk.SUNKEN, anchor=tk.W)
        status_bar.pack(side=tk.BOTTOM, fill=tk.X)

    # ---------- Data Tab ----------
    def build_data_tab(self, parent):
        ctrl = ttk.Frame(parent)
        ctrl.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        info_frame = ttk.LabelFrame(ctrl, text="Coordinate System & Angle Convention")
        info_frame.grid(row=0, column=0, columnspan=4, pady=5, sticky="ew")
        ttk.Label(info_frame, text="X: horizontal → right, Y: vertical → up.  Heading = degrees from +X, counter‑clockwise positive.",
                  font=("Arial", 9, "italic")).pack(padx=5, pady=2)

        ttk.Label(ctrl, text="Data Loading", font=("Arial", 12, "bold")).grid(row=1, column=0, columnspan=4, pady=5, sticky="w")

        # CSV section
        ttk.Label(ctrl, text="Load from CSV:", font=("Arial", 10, "bold")).grid(row=2, column=0, columnspan=4, sticky="w", padx=5)

        # XY
        ttk.Label(ctrl, text="XY (x, y):").grid(row=3, column=0, padx=5, pady=2, sticky="e")
        self.txy_label = ttk.Label(ctrl, text="No file", foreground="gray")
        self.txy_label.grid(row=3, column=1, padx=5, pady=2, sticky="w")
        ttk.Button(ctrl, text="Load", command=self.t_load_xy).grid(row=3, column=2, padx=5, pady=2)
        ttk.Button(ctrl, text="Clear", command=self.t_clear_xy).grid(row=3, column=3, padx=5, pady=2)

        # T-S-Steering
        ttk.Label(ctrl, text="T-S-Steering (time, speed, steering):").grid(row=4, column=0, padx=5, pady=2, sticky="e")
        self.ttsh_label = ttk.Label(ctrl, text="No file", foreground="gray")
        self.ttsh_label.grid(row=4, column=1, padx=5, pady=2, sticky="w")
        ttk.Button(ctrl, text="Load", command=self.t_load_tsh).grid(row=4, column=2, padx=5, pady=2)
        ttk.Button(ctrl, text="Clear", command=self.t_clear_tsh).grid(row=4, column=3, padx=5, pady=2)

        # Time-X-Y
        ttk.Label(ctrl, text="Time-X-Y (time, x, y):").grid(row=5, column=0, padx=5, pady=2, sticky="e")
        self.txy_time_label = ttk.Label(ctrl, text="No file", foreground="gray")
        self.txy_time_label.grid(row=5, column=1, padx=5, pady=2, sticky="w")
        ttk.Button(ctrl, text="Load", command=self.t_load_txy).grid(row=5, column=2, padx=5, pady=2)
        ttk.Button(ctrl, text="Clear", command=self.t_clear_txy).grid(row=5, column=3, padx=5, pady=2)

        # Manual input
        ttk.Label(ctrl, text="Manual Input (comma‑separated or linspace):", font=("Arial", 10, "bold")).grid(row=6, column=0, columnspan=4, sticky="w", padx=5, pady=(10,0))

        ttk.Label(ctrl, text="Manual mode:").grid(row=7, column=0, padx=5, pady=2, sticky="e")
        self.manual_mode = ttk.Combobox(ctrl, values=["T-S-Steering (time,speed,steering)", "Time-X-Y (time,x,y)"], state="readonly", width=25)
        self.manual_mode.set("T-S-Steering (time,speed,steering)")
        self.manual_mode.grid(row=7, column=1, columnspan=2, padx=5, pady=2, sticky="w")

        ttk.Label(ctrl, text="Time:").grid(row=8, column=0, padx=5, pady=2, sticky="e")
        self.manual_time = ttk.Entry(ctrl, width=30)
        self.manual_time.grid(row=8, column=1, padx=5, pady=2, sticky="w")
        ttk.Label(ctrl, text="Data 1 (speed or x):").grid(row=9, column=0, padx=5, pady=2, sticky="e")
        self.manual_data1 = ttk.Entry(ctrl, width=30)
        self.manual_data1.grid(row=9, column=1, padx=5, pady=2, sticky="w")
        ttk.Label(ctrl, text="Data 2 (steering or y):").grid(row=10, column=0, padx=5, pady=2, sticky="e")
        self.manual_data2 = ttk.Entry(ctrl, width=30)
        self.manual_data2.grid(row=10, column=1, padx=5, pady=2, sticky="w")

        ttk.Button(ctrl, text="Load from Input", command=self.load_manual).grid(row=11, column=0, padx=5, pady=2)
        ttk.Button(ctrl, text="Clear Manual", command=self.clear_manual).grid(row=11, column=1, padx=5, pady=2)

        # Background image
        ttk.Label(ctrl, text="Background Image:").grid(row=12, column=0, padx=5, pady=2, sticky="e")
        self.img_label = ttk.Label(ctrl, text="No image", foreground="gray")
        self.img_label.grid(row=12, column=1, padx=5, pady=2, sticky="w")
        ttk.Button(ctrl, text="Load", command=self.load_background).grid(row=12, column=2, padx=5, pady=2)
        ttk.Button(ctrl, text="Clear", command=self.clear_background).grid(row=12, column=3, padx=5, pady=2)

        # Clear All
        ttk.Button(ctrl, text="Clear All", command=self.clear_all).grid(row=13, column=0, columnspan=4, pady=10)

        # Image extents
        ttk.Label(ctrl, text="Image Extents (real-world)", font=("Arial", 10, "bold")).grid(row=14, column=0, columnspan=4, pady=5, sticky="w")
        ttk.Label(ctrl, text="X min:").grid(row=15, column=0, padx=5, pady=2, sticky="e")
        ttk.Entry(ctrl, width=10, textvariable=self.img_xmin).grid(row=15, column=1, padx=5, pady=2, sticky="w")
        ttk.Label(ctrl, text="X max:").grid(row=16, column=0, padx=5, pady=2, sticky="e")
        ttk.Entry(ctrl, width=10, textvariable=self.img_xmax).grid(row=16, column=1, padx=5, pady=2, sticky="w")
        ttk.Label(ctrl, text="Y min:").grid(row=17, column=0, padx=5, pady=2, sticky="e")
        ttk.Entry(ctrl, width=10, textvariable=self.img_ymin).grid(row=17, column=1, padx=5, pady=2, sticky="w")
        ttk.Label(ctrl, text="Y max:").grid(row=18, column=0, padx=5, pady=2, sticky="e")
        ttk.Entry(ctrl, width=10, textvariable=self.img_ymax).grid(row=18, column=1, padx=5, pady=2, sticky="w")
        ttk.Button(ctrl, text="Apply Image Extents", command=self.apply_image_extents).grid(row=19, column=0, columnspan=4, pady=5)

        self.data_source_label = ttk.Label(ctrl, text="Data source: none", foreground="gray")
        self.data_source_label.grid(row=20, column=0, columnspan=4, pady=5, sticky="w")

    # ---------- Trajectory Tab ----------
    def build_trajectory_tab(self, parent):
        ctrl = ttk.Frame(parent)
        ctrl.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        ttk.Label(ctrl, text="Trajectory Controls (changes update plot automatically)", font=("Arial", 12, "bold")).grid(row=0, column=0, columnspan=2, pady=5, sticky="w")

        # Integration parameters
        self.integ_frame = ttk.LabelFrame(ctrl, text="Integration Parameters (for T-S-Steering & Time-X-Y)")
        self.integ_frame.grid(row=1, column=0, columnspan=2, pady=5, sticky="ew")
        self.integ_frame.columnconfigure(1, weight=1)

        ttk.Label(self.integ_frame, text="Start X (x0):").grid(row=0, column=0, padx=5, pady=2, sticky="e")
        self.t_x0 = tk.StringVar(value="0.0")
        self.t_x0.trace('w', lambda *args: self.t_plot(force=True))
        ttk.Entry(self.integ_frame, width=10, textvariable=self.t_x0).grid(row=0, column=1, padx=5, pady=2, sticky="w")
        ttk.Label(self.integ_frame, text="Start Y (y0):").grid(row=1, column=0, padx=5, pady=2, sticky="e")
        self.t_y0 = tk.StringVar(value="0.0")
        self.t_y0.trace('w', lambda *args: self.t_plot(force=True))
        ttk.Entry(self.integ_frame, width=10, textvariable=self.t_y0).grid(row=1, column=1, padx=5, pady=2, sticky="w")
        ttk.Label(self.integ_frame, text="Initial heading (deg):").grid(row=2, column=0, padx=5, pady=2, sticky="e")
        self.t_heading0 = tk.StringVar(value="0.0")
        self.t_heading0.trace('w', lambda *args: self.t_plot(force=True))
        ttk.Entry(self.integ_frame, width=10, textvariable=self.t_heading0).grid(row=2, column=1, padx=5, pady=2, sticky="w")
        ttk.Label(self.integ_frame, text="(Heading = initial + cumsum(steering))").grid(row=3, column=0, columnspan=2, padx=5, pady=2, sticky="w")

        ttk.Label(self.integ_frame, text="Direction:").grid(row=4, column=0, padx=5, pady=2, sticky="e")
        self.direction_var = tk.StringVar(value="Forward")
        self.direction_var.trace('w', lambda *args: self.t_plot(force=True))
        direction_menu = ttk.Combobox(self.integ_frame, textvariable=self.direction_var, values=["Forward", "Inverse"], state="readonly", width=12)
        direction_menu.grid(row=4, column=1, padx=5, pady=2, sticky="w")
        ttk.Label(self.integ_frame, text="(Uses |dt|; direction determines sign)").grid(row=5, column=0, columnspan=2, padx=5, pady=2, sticky="w")

        # Plot style
        style_frame = ttk.LabelFrame(ctrl, text="Plot Style")
        style_frame.grid(row=2, column=0, columnspan=2, pady=5, sticky="ew")
        style_frame.columnconfigure(1, weight=1)

        ttk.Label(style_frame, text="Line style:").grid(row=0, column=0, padx=5, pady=2, sticky="e")
        self.t_linestyle = tk.StringVar(value="solid")
        self.t_linestyle.trace('w', lambda *args: self.t_plot(force=True))
        ttk.Combobox(style_frame, textvariable=self.t_linestyle, values=["solid", "dashed", "dotted", "dashdot", "none"], state="readonly", width=12).grid(row=0, column=1, padx=5, pady=2, sticky="w")

        ttk.Label(style_frame, text="Marker style:").grid(row=1, column=0, padx=5, pady=2, sticky="e")
        self.t_marker = tk.StringVar(value="o")
        self.t_marker.trace('w', lambda *args: self.t_plot(force=True))
        ttk.Combobox(style_frame, textvariable=self.t_marker, values=["o", "s", "^", "D", "x", "+", "none"], state="readonly", width=12).grid(row=1, column=1, padx=5, pady=2, sticky="w")

        ttk.Label(style_frame, text="Marker size:").grid(row=2, column=0, padx=5, pady=2, sticky="e")
        self.t_ms = tk.StringVar(value="6")
        self.t_ms.trace('w', lambda *args: self.t_plot(force=True))
        ttk.Entry(style_frame, width=10, textvariable=self.t_ms).grid(row=2, column=1, padx=5, pady=2, sticky="w")

        color_frame = ttk.Frame(style_frame)
        color_frame.grid(row=3, column=0, columnspan=2, padx=5, pady=2, sticky="w")
        ttk.Label(color_frame, text="Colour by heading:").pack(side=tk.LEFT, padx=2)
        self.t_color_by_heading = tk.BooleanVar(value=True)
        self.t_color_by_heading.trace('w', lambda *args: self.t_plot(force=True))
        ttk.Checkbutton(color_frame, variable=self.t_color_by_heading).pack(side=tk.LEFT, padx=2)

        single_color_frame = ttk.Frame(style_frame)
        single_color_frame.grid(row=4, column=0, columnspan=2, padx=5, pady=2, sticky="w")
        ttk.Label(single_color_frame, text="Single colour:").pack(side=tk.LEFT, padx=2)
        self.t_color_entry = tk.StringVar(value="blue")
        self.t_color_entry.trace('w', lambda *args: self.t_plot(force=True))
        ttk.Entry(single_color_frame, width=12, textvariable=self.t_color_entry).pack(side=tk.LEFT, padx=2)
        ttk.Button(single_color_frame, text="Pick", command=self.t_pick_color).pack(side=tk.LEFT, padx=2)

        ttk.Label(style_frame, text="Colormap (when colour by heading):").grid(row=5, column=0, padx=5, pady=2, sticky="e")
        self.t_cmap = tk.StringVar(value="Viridis")
        self.t_cmap.trace('w', lambda *args: self.t_plot(force=True))
        ttk.Combobox(style_frame, textvariable=self.t_cmap, values=list(CMAPS.keys()), state="readonly", width=18).grid(row=5, column=1, padx=5, pady=2, sticky="w")

        self.integ_frame.grid_remove()

    # ---------- Statistics Tab (Unified) ----------
    def build_stats_tab(self, parent):
        ctrl = ttk.Frame(parent)
        ctrl.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        ttk.Label(ctrl, text="Trajectory Statistics", font=("Arial", 12, "bold")).grid(row=0, column=0, pady=5, sticky="w")
        self.stats_info = ttk.Label(ctrl, text="Load any trajectory to compute statistics.", foreground="gray")
        self.stats_info.grid(row=1, column=0, padx=5, pady=5, sticky="w")

        # Summary stats frame
        summary_frame = ttk.LabelFrame(ctrl, text="Summary")
        summary_frame.grid(row=2, column=0, padx=5, pady=5, sticky="ew")
        self.summary_label = ttk.Label(summary_frame, text="", foreground="black")
        self.summary_label.pack(padx=5, pady=2, anchor="w")

        # Data table
        self.stats_tree = ttk.Treeview(ctrl, columns=("time", "x", "y", "speed", "accel", "distance", "heading"), show="headings", height=12)
        self.stats_tree.grid(row=3, column=0, padx=5, pady=5, sticky="nsew")
        for col in ("time", "x", "y", "speed", "accel", "distance", "heading"):
            self.stats_tree.heading(col, text=col)
            self.stats_tree.column(col, width=80, anchor="center")
        scrollbar = ttk.Scrollbar(ctrl, orient="vertical", command=self.stats_tree.yview)
        scrollbar.grid(row=3, column=1, sticky="ns")
        self.stats_tree.configure(yscrollcommand=scrollbar.set)

        # Buttons
        btn_frame = ttk.Frame(ctrl)
        btn_frame.grid(row=4, column=0, pady=10, sticky="w")
        ttk.Button(btn_frame, text="Export Statistics CSV", command=self.export_stats_csv).pack(side=tk.LEFT, padx=5)
        ttk.Button(btn_frame, text="Plot Metrics", command=self.plot_metrics).pack(side=tk.LEFT, padx=5)

        ctrl.columnconfigure(0, weight=1)
        ctrl.rowconfigure(3, weight=1)

    # ---------- Manual Input ----------
    def parse_array_string(self, s):
        s = s.strip()
        if not s:
            return None
        match = re.match(r'linspace\s*\(\s*([\d\.\-]+)\s*,\s*([\d\.\-]+)\s*,\s*([\d]+)\s*\)', s, re.IGNORECASE)
        if match:
            start = float(match.group(1))
            stop = float(match.group(2))
            num = int(match.group(3))
            return np.linspace(start, stop, num)
        else:
            parts = [x.strip() for x in s.split(',') if x.strip()]
            try:
                return np.array([float(x) for x in parts])
            except ValueError:
                raise ValueError(f"Could not parse: {s}")

    def load_manual(self):
        try:
            mode = self.manual_mode.get()
            t_str = self.manual_time.get()
            d1_str = self.manual_data1.get()
            d2_str = self.manual_data2.get()
            if not t_str or not d1_str or not d2_str:
                messagebox.showwarning("Incomplete input", "Please fill all three fields.")
                return
            t = self.parse_array_string(t_str)
            d1 = self.parse_array_string(d1_str)
            d2 = self.parse_array_string(d2_str)
            if t is None or d1 is None or d2 is None:
                messagebox.showwarning("Empty input", "One or more fields are empty.")
                return
            if not (len(t) == len(d1) == len(d2)):
                messagebox.showerror("Length mismatch", f"Time ({len(t)}), Data1 ({len(d1)}), Data2 ({len(d2)}) must have same length.")
                return
            if "T-S-Steering" in mode:
                self.t_time = t
                self.t_speed = d1
                self.t_steering = d2
                self.traj_type = 'tsh'
                self.data_source = 'manual'
                self.ttsh_label.config(text="Manual input", foreground="black")
                self.data_source_label.config(text="Data source: Manual T-S-Steering", foreground="green")
                self.set_status(f"Loaded manual T-S-Steering with {len(t)} points")
            else:  # Time-X-Y
                self.t_time = t
                self.t_x = d1
                self.t_y = d2
                self.traj_type = 'txy'
                self.data_source = 'manual'
                self.txy_time_label.config(text="Manual input", foreground="black")
                self.data_source_label.config(text="Data source: Manual Time-X-Y", foreground="green")
                self.set_status(f"Loaded manual Time-X-Y with {len(t)} points")
            self.current_tab = "trajectory"
            self.integ_frame.grid()
            self.t_plot(force=True)
            self.update_stats()
        except Exception as e:
            messagebox.showerror("Parse error", f"Failed to parse manual input:\n{str(e)}")
            self.set_status("Manual input failed")

    def clear_manual(self):
        self.manual_time.delete(0, tk.END)
        self.manual_data1.delete(0, tk.END)
        self.manual_data2.delete(0, tk.END)
        self.t_clear_tsh()
        self.t_clear_txy()
        self.data_source_label.config(text="Data source: none", foreground="gray")

    # ---------- Load CSV ----------
    def t_load_xy(self):
        path = filedialog.askopenfilename(filetypes=[("CSV", "*.csv"), ("All", "*.*")])
        if not path:
            return
        try:
            df = pd.read_csv(path)
            if df.shape[1] < 2:
                raise ValueError("CSV must have at least 2 columns: x, y")
            self.t_x = df.iloc[:, 0].values
            self.t_y = df.iloc[:, 1].values
            self.traj_type = 'xy'
            self.data_source = 'csv'
            self.txy_label.config(text=os.path.basename(path), foreground="black")
            self.data_source_label.config(text="Data source: CSV XY", foreground="green")
            self.set_status(f"Loaded XY trajectory with {len(self.t_x)} points")
            self.current_tab = "trajectory"
            self.integ_frame.grid_remove()
            self.t_plot(force=True)
            self.update_stats()
        except Exception as e:
            messagebox.showerror("Error", f"Failed to load CSV: {e}")

    def t_load_tsh(self):
        path = filedialog.askopenfilename(filetypes=[("CSV", "*.csv"), ("All", "*.*")])
        if not path:
            return
        try:
            df = pd.read_csv(path)
            if df.shape[1] < 3:
                raise ValueError("CSV must have at least 3 columns: time, speed, steering_angle")
            self.t_time = df.iloc[:, 0].values
            self.t_speed = df.iloc[:, 1].values
            self.t_steering = df.iloc[:, 2].values
            self.traj_type = 'tsh'
            self.data_source = 'csv'
            self.ttsh_label.config(text=os.path.basename(path), foreground="black")
            self.data_source_label.config(text="Data source: CSV T-S-Steering", foreground="green")
            self.set_status(f"Loaded T-S-Steering trajectory with {len(self.t_time)} points")
            self.current_tab = "trajectory"
            self.integ_frame.grid()
            self.t_plot(force=True)
            self.update_stats()
        except Exception as e:
            messagebox.showerror("Error", f"Failed to load CSV: {e}")

    def t_load_txy(self):
        path = filedialog.askopenfilename(filetypes=[("CSV", "*.csv"), ("All", "*.*")])
        if not path:
            return
        try:
            df = pd.read_csv(path)
            if df.shape[1] < 3:
                raise ValueError("CSV must have at least 3 columns: time, x, y")
            self.t_time = df.iloc[:, 0].values
            self.t_x = df.iloc[:, 1].values
            self.t_y = df.iloc[:, 2].values
            self.traj_type = 'txy'
            self.data_source = 'csv'
            self.txy_time_label.config(text=os.path.basename(path), foreground="black")
            self.data_source_label.config(text="Data source: CSV Time-X-Y", foreground="green")
            self.set_status(f"Loaded Time-X-Y trajectory with {len(self.t_time)} points")
            self.current_tab = "trajectory"
            self.integ_frame.grid()
            self.t_plot(force=True)
            self.update_stats()
        except Exception as e:
            messagebox.showerror("Error", f"Failed to load CSV: {e}")

    # ---------- Clear ----------
    def t_clear_xy(self):
        self.t_x = self.t_y = None
        if self.traj_type == 'xy':
            self.traj_type = None
        self.txy_label.config(text="No file", foreground="gray")
        self.data_source_label.config(text="Data source: none", foreground="gray")
        self.set_status("XY trajectory cleared")
        self.plot_initial_guide()
        self.update_stats()

    def t_clear_tsh(self):
        self.t_time = self.t_speed = self.t_steering = None
        if self.traj_type == 'tsh':
            self.traj_type = None
        self.ttsh_label.config(text="No file", foreground="gray")
        self.data_source_label.config(text="Data source: none", foreground="gray")
        self.integ_frame.grid_remove()
        self.set_status("T-S-Steering trajectory cleared")
        self.plot_initial_guide()
        self.update_stats()

    def t_clear_txy(self):
        self.t_time = self.t_x = self.t_y = None
        if self.traj_type == 'txy':
            self.traj_type = None
        self.txy_time_label.config(text="No file", foreground="gray")
        self.data_source_label.config(text="Data source: none", foreground="gray")
        self.set_status("Time-X-Y trajectory cleared")
        self.plot_initial_guide()
        self.update_stats()

    def clear_background(self):
        self.bg_image = None
        self.img_label.config(text="No image", foreground="gray")
        self.set_status("Background image cleared")
        self.plot_initial_guide()

    def clear_all(self):
        self.t_clear_xy()
        self.t_clear_tsh()
        self.t_clear_txy()
        self.clear_background()
        self.clear_manual()
        self.img_xmin.set(0.0)
        self.img_xmax.set(100.0)
        self.img_ymin.set(0.0)
        self.img_ymax.set(100.0)
        self.set_status("All data cleared")
        self.plot_initial_guide()
        self.update_stats()

    # ---------- Background ----------
    def load_background(self):
        path = filedialog.askopenfilename(filetypes=[("Image", "*.png *.jpg *.jpeg *.tif *.tiff"), ("All", "*.*")])
        if not path:
            return
        try:
            self.bg_image = mpimg.imread(path)
            self.img_label.config(text=os.path.basename(path), foreground="black")
            self.set_status("Image loaded. Set extents and click 'Apply Image Extents'.")
            self.plot_initial_guide()
        except Exception as e:
            messagebox.showerror("Error", f"Failed to load image: {e}")

    def apply_image_extents(self):
        self.update_current_plot()

    # ---------- Plot ----------
    def plot_initial_guide(self):
        self.ax.clear()
        if self.bg_image is not None:
            xmin = self.img_xmin.get()
            xmax = self.img_xmax.get()
            ymin = self.img_ymin.get()
            ymax = self.img_ymax.get()
            self.ax.imshow(self.bg_image, extent=(xmin, xmax, ymin, ymax), origin='lower')
            self.ax.set_xlim(xmin, xmax)
            self.ax.set_ylim(ymin, ymax)
        self.ax.set_title("XYZ Trajectory Map – Load data and configure")
        self.ax.set_xlabel("X")
        self.ax.set_ylabel("Y")
        self.canvas.draw()

    def update_current_plot(self):
        if self.current_tab == "trajectory" and (self.t_x is not None or self.t_time is not None or self.traj_type is not None):
            self.t_plot(force=True)
        else:
            self.plot_initial_guide()

    def t_plot(self, force=False):
        if self.traj_type is None:
            return
        try:
            linestyle = self.t_linestyle.get()
            marker = self.t_marker.get()
            ms = float(self.t_ms.get())
            color_by = self.t_color_by_heading.get()
            cmap_name = self.t_cmap.get()
            single_color = self.t_color_entry.get().strip()
            direction = self.direction_var.get()
        except Exception:
            return

        self.ax.clear()
        if self.t_colorbar is not None:
            try:
                self.t_colorbar.remove()
                self.t_colorbar = None
            except:
                pass

        if self.bg_image is not None:
            xi_min = self.img_xmin.get()
            xi_max = self.img_xmax.get()
            yi_min = self.img_ymin.get()
            yi_max = self.img_ymax.get()
            self.ax.imshow(self.bg_image, extent=(xi_min, xi_max, yi_min, yi_max), origin='lower', alpha=1.0)

        if self.traj_type == 'xy':
            x, y = self.t_x, self.t_y
            color = single_color if single_color else "blue"
            self.ax.plot(x, y, linestyle=linestyle, color=color, linewidth=2, label='Trajectory')
            if marker != "none":
                self.ax.scatter(x, y, marker=marker, s=ms, c=color, alpha=0.6, edgecolors='k')
            self.ax.legend()

        elif self.traj_type == 'tsh':
            try:
                x0 = float(self.t_x0.get())
                y0 = float(self.t_y0.get())
                heading0 = float(self.t_heading0.get())
            except:
                return

            dt = np.abs(np.diff(self.t_time))
            if direction == "Inverse":
                dt = -dt
                self.set_status("Inverse trajectory")
            else:
                self.set_status("Forward trajectory")

            heading_accum = np.cumsum(self.t_steering) + heading0
            heading_rad = np.radians(heading_accum)

            speed_mid = (self.t_speed[:-1] + self.t_speed[1:]) / 2
            dx = speed_mid * np.cos(heading_rad[:-1]) * dt
            dy = speed_mid * np.sin(heading_rad[:-1]) * dt
            x = np.concatenate(([x0], x0 + np.cumsum(dx)))
            y = np.concatenate(([y0], y0 + np.cumsum(dy)))

            if color_by:
                cmap_key = CMAPS.get(cmap_name, "viridis")
                norm = Normalize(vmin=heading_accum.min(), vmax=heading_accum.max())
                sc = self.ax.scatter(x, y, c=heading_accum, cmap=cmap_key, norm=norm,
                                     s=ms, alpha=0.8, edgecolors='k', linewidth=0.5)
                if self.t_colorbar is not None:
                    try:
                        self.t_colorbar.remove()
                    except:
                        pass
                self.t_colorbar = self.fig.colorbar(sc, ax=self.ax, label="Heading (deg)")
            else:
                color = single_color if single_color else "blue"
                self.ax.plot(x, y, linestyle=linestyle, color=color, linewidth=2, label='Trajectory')
                if marker != "none":
                    self.ax.scatter(x, y, marker=marker, s=ms, c=color, alpha=0.6, edgecolors='k')
                self.ax.legend()

            self.t_x, self.t_y = x, y

        elif self.traj_type == 'txy':
            x, y = self.t_x, self.t_y
            color = single_color if single_color else "blue"
            self.ax.plot(x, y, linestyle=linestyle, color=color, linewidth=2, label='Trajectory')
            if marker != "none":
                self.ax.scatter(x, y, marker=marker, s=ms, c=color, alpha=0.6, edgecolors='k')
            self.ax.legend()

        self.ax.set_xlabel("X")
        self.ax.set_ylabel("Y")
        self.ax.set_title("Trajectory")
        self.canvas.draw()
        self.current_tab = "trajectory"
        self.set_status("Trajectory plotted")

    # ---------- Unified Statistics ----------
    def compute_stats(self):
        """Compute statistics for any loaded trajectory type."""
        if self.traj_type is None or self.t_x is None or self.t_y is None:
            return None

        n = len(self.t_x)
        # Time
        if self.t_time is not None:
            t = np.asarray(self.t_time)
        else:
            t = np.arange(n, dtype=float)  # synthetic time

        x = np.asarray(self.t_x)
        y = np.asarray(self.t_y)

        # Distance (cumulative)
        dx = np.diff(x)
        dy = np.diff(y)
        ds = np.sqrt(dx**2 + dy**2)
        dist = np.concatenate(([0], np.cumsum(ds)))

        # Speed (using gradient of distance with respect to time)
        if n > 1:
            speed = np.gradient(dist, t)
            accel = np.gradient(speed, t)
        else:
            speed = np.array([0.0])
            accel = np.array([0.0])

        # Heading (if available)
        if self.traj_type == 'tsh' and self.t_steering is not None:
            heading0 = float(self.t_heading0.get()) if self.t_heading0.get() else 0.0
            heading = np.cumsum(self.t_steering) + heading0
        else:
            # Compute heading from velocity direction
            if n > 1:
                vx = np.gradient(x, t)
                vy = np.gradient(y, t)
                heading = np.degrees(np.arctan2(vy, vx))
            else:
                heading = np.array([0.0])

        # Build DataFrame
        df = pd.DataFrame({
            'time': t,
            'x': x,
            'y': y,
            'speed': speed,
            'accel': accel,
            'distance': dist,
            'heading': heading
        })
        return df

    def update_stats(self):
        """Update the statistics tab with computed data."""
        df = self.compute_stats()
        if df is None:
            self.stats_info.config(text="Load any trajectory to compute statistics.", foreground="gray")
            for item in self.stats_tree.get_children():
                self.stats_tree.delete(item)
            self.summary_label.config(text="")
            self.stats_df = None
            return

        self.stats_df = df

        # Populate tree
        for item in self.stats_tree.get_children():
            self.stats_tree.delete(item)
        for i, row in df.iterrows():
            self.stats_tree.insert("", "end", values=(
                f"{row['time']:.3f}",
                f"{row['x']:.3f}",
                f"{row['y']:.3f}",
                f"{row['speed']:.3f}",
                f"{row['accel']:.3f}",
                f"{row['distance']:.3f}",
                f"{row['heading']:.1f}"
            ))

        # Summary stats
        summary = f"Points: {len(df)} | "
        summary += f"Speed: min={df['speed'].min():.2f}, max={df['speed'].max():.2f}, mean={df['speed'].mean():.2f}, std={df['speed'].std():.2f} | "
        summary += f"Accel: min={df['accel'].min():.2f}, max={df['accel'].max():.2f}, mean={df['accel'].mean():.2f}, std={df['accel'].std():.2f} | "
        summary += f"Distance: total={df['distance'].iloc[-1]:.2f}"
        self.summary_label.config(text=summary, foreground="black")
        self.stats_info.config(text=f"Statistics computed for {len(df)} points", foreground="black")
        self.set_status("Statistics updated")

    def export_stats_csv(self):
        if self.stats_df is None:
            messagebox.showwarning("No stats", "Load a trajectory first.")
            return
        path = filedialog.asksaveasfilename(defaultextension=".csv", filetypes=[("CSV", "*.csv"), ("All", "*.*")])
        if path:
            self.stats_df.to_csv(path, index=False)
            self.set_status(f"Statistics exported to {path}")

    def plot_metrics(self):
        if self.stats_df is None:
            messagebox.showwarning("No stats", "Load a trajectory first.")
            return
        df = self.stats_df
        fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
        axes[0].plot(df['time'], df['speed'], 'b-', label='Speed')
        axes[0].set_ylabel('Speed')
        axes[0].grid(True)
        axes[0].legend()
        axes[1].plot(df['time'], df['accel'], 'r-', label='Acceleration')
        axes[1].set_ylabel('Acceleration')
        axes[1].grid(True)
        axes[1].legend()
        axes[2].plot(df['time'], df['distance'], 'g-', label='Distance')
        axes[2].set_xlabel('Time' if df['time'].max() > 0 else 'Index')
        axes[2].set_ylabel('Distance')
        axes[2].grid(True)
        axes[2].legend()
        plt.tight_layout()
        plt.show()

    # ---------- Helpers ----------
    def set_status(self, msg):
        self.status_var.set(msg)
        self.update_idletasks()

    def show_coordinate_info(self):
        pass

    def t_pick_color(self):
        color = colorchooser.askcolor(title="Choose trajectory colour")
        if color[1] is not None:
            self.t_color_entry.set(color[1])

    def save_figure(self):
        try:
            if self.fig is None:
                messagebox.showwarning("No figure", "Nothing to save.")
                return
            self.canvas.draw()
            path = filedialog.asksaveasfilename(
                defaultextension=".png",
                filetypes=[("PNG", "*.png"), ("PDF", "*.pdf"), ("All", "*.*")]
            )
            if path:
                self.fig.savefig(path, dpi=300, bbox_inches='tight')
                self.set_status(f"Figure saved to {path}")
        except Exception as e:
            messagebox.showerror("Save error", f"Failed to save figure:\n{str(e)}")
            self.set_status("Save failed")

# ---------- Run ----------
if __name__ == "__main__":
    app = TrajectoryApp()
    app.mainloop()