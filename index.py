"""
Interactive Graph Visualizer with Pathfinding Algorithms
A complete application for creating graphs and visualizing shortest path algorithms
Features: Dynamic graph creation, edge weights, save/load, algorithm visualization
Author: Educational Project
"""

import tkinter as tk
from tkinter import ttk, messagebox, simpledialog, filedialog
import math
import json
import heapq
from collections import deque
from dataclasses import dataclass
from typing import Optional, List, Dict, Tuple, Set
import time


# ==================== Configuration ====================

class Config:
    """Application configuration and constants"""
    
    # Canvas settings
    CANVAS_WIDTH = 1200
    CANVAS_HEIGHT = 700
    
    # Node settings
    NODE_RADIUS = 25
    NODE_COLOR = "#3498DB"
    NODE_SELECTED_COLOR = "#E74C3C"
    NODE_START_COLOR = "#27AE60"
    NODE_END_COLOR = "#E74C3C"
    NODE_VISITED_COLOR = "#9B59B6"
    NODE_PATH_COLOR = "#F39C12"
    NODE_FRONTIER_COLOR = "#1ABC9C"
    NODE_TEXT_COLOR = "#FFFFFF"
    NODE_BORDER_WIDTH = 3
    
    # Edge settings
    EDGE_COLOR = "#34495E"
    EDGE_SELECTED_COLOR = "#E74C3C"
    EDGE_WIDTH = 3
    EDGE_ARROW_SHAPE = (12, 15, 5)
    WEIGHT_BG_COLOR = "#ECF0F1"
    WEIGHT_TEXT_COLOR = "#2C3E50"
    
    # UI Colors
    BG_COLOR = "#ECF0F1"
    PANEL_BG = "#FFFFFF"
    BUTTON_COLOR = "#3498DB"
    BUTTON_HOVER = "#2980B9"
    SUCCESS_COLOR = "#27AE60"
    DANGER_COLOR = "#E74C3C"
    WARNING_COLOR = "#F39C12"
    
    # Animation
    ANIMATION_DELAY = 300  # milliseconds
    
    # Font settings
    FONT_FAMILY = "Segoe UI"
    TITLE_FONT = (FONT_FAMILY, 18, "bold")
    BUTTON_FONT = (FONT_FAMILY, 10, "bold")
    NODE_FONT = (FONT_FAMILY, 12, "bold")
    WEIGHT_FONT = (FONT_FAMILY, 10, "bold")


# ==================== Data Classes ====================

@dataclass
class Point:
    """Represents a 2D point"""
    x: float
    y: float
    
    def distance_to(self, other: 'Point') -> float:
        """Calculate Euclidean distance to another point"""
        return math.sqrt((self.x - other.x)**2 + (self.y - other.y)**2)


class GraphNode:
    """Represents a node in the graph"""
    
    _id_counter = 0
    
    def __init__(self, position: Point, label: str = None):
        self.id = GraphNode._id_counter
        GraphNode._id_counter += 1
        self.position = position
        self.label = label or str(self.id)
        
        # Visual elements
        self.canvas_circle = None
        self.canvas_text = None
        
        # Algorithm data
        self.distance = float('inf')
        self.parent = None
        self.visited = False
        
        # UI state
        self.is_start = False
        self.is_end = False
        self.is_selected = False
        self.is_highlighted = False
    
    def reset_algorithm_data(self):
        """Reset algorithm-related data"""
        self.distance = float('inf')
        self.parent = None
        self.visited = False
        self.is_highlighted = False
    
    def contains_point(self, point: Point) -> bool:
        """Check if a point is inside this node"""
        return self.position.distance_to(point) <= Config.NODE_RADIUS
    
    def to_dict(self) -> dict:
        """Convert to dictionary for serialization"""
        return {
            'id': self.id,
            'label': self.label,
            'x': self.position.x,
            'y': self.position.y
        }
    
    @staticmethod
    def from_dict(data: dict) -> 'GraphNode':
        """Create node from dictionary"""
        node = GraphNode(Point(data['x'], data['y']), data['label'])
        node.id = data['id']
        GraphNode._id_counter = max(GraphNode._id_counter, node.id + 1)
        return node


class GraphEdge:
    """Represents an edge between two nodes"""
    
    def __init__(self, from_node: GraphNode, to_node: GraphNode, weight: float = 1.0, directed: bool = False):
        self.from_node = from_node
        self.to_node = to_node
        self.weight = weight
        self.directed = directed
        
        # Visual elements
        self.canvas_line = None
        self.canvas_weight_bg = None
        self.canvas_weight_text = None
        
        # UI state
        self.is_selected = False
        self.is_highlighted = False
    
    def get_midpoint(self) -> Point:
        """Get the midpoint of the edge"""
        return Point(
            (self.from_node.position.x + self.to_node.position.x) / 2,
            (self.from_node.position.y + self.to_node.position.y) / 2
        )
    
    def contains_point(self, point: Point, tolerance: float = 10) -> bool:
        """Check if a point is near this edge"""
        # Calculate distance from point to line segment
        x1, y1 = self.from_node.position.x, self.from_node.position.y
        x2, y2 = self.to_node.position.x, self.to_node.position.y
        px, py = point.x, point.y
        
        # Vector from node1 to node2
        dx, dy = x2 - x1, y2 - y1
        
        # If nodes are at same position
        if dx == 0 and dy == 0:
            return Point(x1, y1).distance_to(point) <= tolerance
        
        # Parameter t of the projection of point onto the line
        t = max(0, min(1, ((px - x1) * dx + (py - y1) * dy) / (dx * dx + dy * dy)))
        
        # Closest point on line segment
        closest_x = x1 + t * dx
        closest_y = y1 + t * dy
        
        # Distance from point to closest point on segment
        distance = math.sqrt((px - closest_x)**2 + (py - closest_y)**2)
        
        return distance <= tolerance
    
    def to_dict(self) -> dict:
        """Convert to dictionary for serialization"""
        return {
            'from_id': self.from_node.id,
            'to_id': self.to_node.id,
            'weight': self.weight,
            'directed': self.directed
        }


# ==================== Graph Data Structure ====================

class Graph:
    """Graph data structure"""
    
    def __init__(self, directed: bool = False):
        self.nodes: List[GraphNode] = []
        self.edges: List[GraphEdge] = []
        self.directed = directed
        self.start_node: Optional[GraphNode] = None
        self.end_node: Optional[GraphNode] = None
    
    def add_node(self, node: GraphNode):
        """Add a node to the graph"""
        self.nodes.append(node)
    
    def remove_node(self, node: GraphNode):
        """Remove a node and all connected edges"""
        # Remove all edges connected to this node
        self.edges = [e for e in self.edges 
                     if e.from_node != node and e.to_node != node]
        
        # Remove the node
        if node in self.nodes:
            self.nodes.remove(node)
        
        # Clear start/end if necessary
        if self.start_node == node:
            self.start_node = None
        if self.end_node == node:
            self.end_node = None
    
    def add_edge(self, from_node: GraphNode, to_node: GraphNode, weight: float = 1.0):
        """Add an edge between two nodes"""
        # Check if edge already exists
        for edge in self.edges:
            if edge.from_node == from_node and edge.to_node == to_node:
                return edge  # Edge already exists
        
        edge = GraphEdge(from_node, to_node, weight, self.directed)
        self.edges.append(edge)
        return edge
    
    def remove_edge(self, edge: GraphEdge):
        """Remove an edge"""
        if edge in self.edges:
            self.edges.remove(edge)
    
    def get_neighbors(self, node: GraphNode) -> List[Tuple[GraphNode, float]]:
        """Get neighbors of a node with edge weights"""
        neighbors = []
        
        for edge in self.edges:
            if edge.from_node == node:
                neighbors.append((edge.to_node, edge.weight))
            elif not self.directed and edge.to_node == node:
                neighbors.append((edge.from_node, edge.weight))
        
        return neighbors
    
    def reset_algorithm_data(self):
        """Reset all algorithm-related data"""
        for node in self.nodes:
            node.reset_algorithm_data()
        
        for edge in self.edges:
            edge.is_highlighted = False
    
    def clear(self):
        """Clear all nodes and edges"""
        self.nodes.clear()
        self.edges.clear()
        self.start_node = None
        self.end_node = None
        GraphNode._id_counter = 0
    
    def to_dict(self) -> dict:
        """Convert graph to dictionary for serialization"""
        return {
            'directed': self.directed,
            'nodes': [node.to_dict() for node in self.nodes],
            'edges': [edge.to_dict() for edge in self.edges],
            'start_id': self.start_node.id if self.start_node else None,
            'end_id': self.end_node.id if self.end_node else None
        }
    
    @staticmethod
    def from_dict(data: dict) -> 'Graph':
        """Create graph from dictionary"""
        graph = Graph(data['directed'])
        
        # Create nodes
        node_map = {}
        for node_data in data['nodes']:
            node = GraphNode.from_dict(node_data)
            graph.add_node(node)
            node_map[node.id] = node
        
        # Create edges
        for edge_data in data['edges']:
            from_node = node_map[edge_data['from_id']]
            to_node = node_map[edge_data['to_id']]
            graph.add_edge(from_node, to_node, edge_data['weight'])
        
        # Set start and end
        if data['start_id'] is not None:
            graph.start_node = node_map[data['start_id']]
            graph.start_node.is_start = True
        
        if data['end_id'] is not None:
            graph.end_node = node_map[data['end_id']]
            graph.end_node.is_end = True
        
        return graph


# ==================== Pathfinding Algorithms ====================

class PathfindingAlgorithms:
    """Collection of pathfinding algorithms"""
    
    @staticmethod
    def heuristic(node1: GraphNode, node2: GraphNode) -> float:
        """Euclidean distance heuristic for A*"""
        return node1.position.distance_to(node2.position)
    
    @staticmethod
    def reconstruct_path(end_node: GraphNode) -> List[GraphNode]:
        """Reconstruct path from end to start"""
        path = []
        current = end_node
        while current:
            path.append(current)
            current = current.parent
        return list(reversed(path))
    
    @staticmethod
    def dijkstra(graph: Graph, start: GraphNode, end: GraphNode, 
                 callback=None) -> Tuple[Optional[List[GraphNode]], List[GraphNode]]:
        """Dijkstra's algorithm"""
        graph.reset_algorithm_data()
        
        start.distance = 0
        pq = [(0, start.id, start)]
        visited_order = []
        
        while pq:
            current_dist, _, current = heapq.heappop(pq)
            
            if current.visited:
                continue
            
            current.visited = True
            visited_order.append(current)
            
            if callback:
                callback('visit', current)
            
            if current == end:
                path = PathfindingAlgorithms.reconstruct_path(end)
                return path, visited_order
            
            for neighbor, weight in graph.get_neighbors(current):
                if neighbor.visited:
                    continue
                
                new_distance = current.distance + weight
                
                if new_distance < neighbor.distance:
                    neighbor.distance = new_distance
                    neighbor.parent = current
                    heapq.heappush(pq, (new_distance, neighbor.id, neighbor))
                    
                    if callback:
                        callback('frontier', neighbor)
        
        return None, visited_order
    
    @staticmethod
    def a_star(graph: Graph, start: GraphNode, end: GraphNode,
               callback=None) -> Tuple[Optional[List[GraphNode]], List[GraphNode]]:
        """A* algorithm"""
        graph.reset_algorithm_data()
        
        start.distance = 0
        f_score = PathfindingAlgorithms.heuristic(start, end)
        pq = [(f_score, start.id, start)]
        visited_order = []
        
        while pq:
            _, _, current = heapq.heappop(pq)
            
            if current.visited:
                continue
            
            current.visited = True
            visited_order.append(current)
            
            if callback:
                callback('visit', current)
            
            if current == end:
                path = PathfindingAlgorithms.reconstruct_path(end)
                return path, visited_order
            
            for neighbor, weight in graph.get_neighbors(current):
                if neighbor.visited:
                    continue
                
                new_distance = current.distance + weight
                
                if new_distance < neighbor.distance:
                    neighbor.distance = new_distance
                    neighbor.parent = current
                    f = new_distance + PathfindingAlgorithms.heuristic(neighbor, end)
                    heapq.heappush(pq, (f, neighbor.id, neighbor))
                    
                    if callback:
                        callback('frontier', neighbor)
        
        return None, visited_order
    
    @staticmethod
    def bfs(graph: Graph, start: GraphNode, end: GraphNode,
            callback=None) -> Tuple[Optional[List[GraphNode]], List[GraphNode]]:
        """Breadth-First Search (ignores weights)"""
        graph.reset_algorithm_data()
        
        queue = deque([start])
        start.visited = True
        visited_order = []
        
        while queue:
            current = queue.popleft()
            visited_order.append(current)
            
            if callback:
                callback('visit', current)
            
            if current == end:
                path = PathfindingAlgorithms.reconstruct_path(end)
                return path, visited_order
            
            for neighbor, _ in graph.get_neighbors(current):
                if not neighbor.visited:
                    neighbor.visited = True
                    neighbor.parent = current
                    queue.append(neighbor)
                    
                    if callback:
                        callback('frontier', neighbor)
        
        return None, visited_order


# ==================== Tooltip Widget ====================

class ToolTip:
    """Tooltip widget for displaying help text"""
    
    def __init__(self, widget, text):
        self.widget = widget
        self.text = text
        self.tooltip_window = None
        
        widget.bind("<Enter>", self.show_tooltip)
        widget.bind("<Leave>", self.hide_tooltip)
    
    def show_tooltip(self, event=None):
        """Display tooltip"""
        if self.tooltip_window or not self.text:
            return
        
        x = self.widget.winfo_rootx() + 20
        y = self.widget.winfo_rooty() + self.widget.winfo_height() + 5
        
        self.tooltip_window = tw = tk.Toplevel(self.widget)
        tw.wm_overrideredirect(True)
        tw.wm_geometry(f"+{x}+{y}")
        
        label = tk.Label(
            tw, text=self.text, justify='left',
            background="#2C3E50", foreground="white",
            relief='solid', borderwidth=1,
            font=(Config.FONT_FAMILY, 9), padx=5, pady=3
        )
        label.pack()
    
    def hide_tooltip(self, event=None):
        """Hide tooltip"""
        if self.tooltip_window:
            self.tooltip_window.destroy()
            self.tooltip_window = None


# ==================== Main Application ====================

class GraphVisualizer:
    """Main application class"""
    
    def __init__(self, root):
        self.root = root
        self.root.title("Interactive Graph Visualizer - Pathfinding Algorithms")
        self.root.configure(bg=Config.BG_COLOR)
        
        # Graph and state
        self.graph = Graph(directed=False)
        self.selected_node = None
        self.first_node_for_edge = None
        self.dragging_node = None
        self.drag_offset = Point(0, 0)
        
        # UI state
        self.mode = "add_node"  # add_node, add_edge, set_start, set_end, delete, move
        self.is_animating = False
        self.animation_speed = 300
        
        # Setup UI
        self.setup_ui()
        self.show_welcome_dialog()
    
    def setup_ui(self):
        """Setup the user interface"""
        # Main container
        main_container = tk.Frame(self.root, bg=Config.BG_COLOR)
        main_container.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # Title
        title_frame = tk.Frame(main_container, bg=Config.BG_COLOR)
        title_frame.pack(fill=tk.X, pady=(0, 10))
        
        title_label = tk.Label(
            title_frame,
            text="🌐 Interactive Graph Visualizer",
            font=Config.TITLE_FONT,
            bg=Config.BG_COLOR,
            fg=Config.BUTTON_COLOR
        )
        title_label.pack()
        
        # Content frame
        content_frame = tk.Frame(main_container, bg=Config.BG_COLOR)
        content_frame.pack(fill=tk.BOTH, expand=True)
        
        # Left panel (controls)
        self.setup_control_panel(content_frame)
        
        # Right panel (canvas)
        self.setup_canvas_panel(content_frame)
        
        # Status bar
        self.setup_status_bar(main_container)
    
    def setup_control_panel(self, parent):
        """Setup control panel"""
        panel = tk.Frame(parent, bg=Config.PANEL_BG, relief=tk.RAISED, borderwidth=2)
        panel.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 10))
        
        # Mode section
        self.create_section_label(panel, "🎨 Edit Mode")
        
        self.mode_var = tk.StringVar(value="add_node")
        modes = [
            ("➕ Add Node", "add_node", "Click on canvas to add nodes"),
            ("🔗 Add Edge", "add_edge", "Click two nodes to connect them"),
            ("🏁 Set Start", "set_start", "Click a node to set as start"),
            ("🎯 Set End", "set_end", "Click a node to set as end"),
            ("↔️ Move Node", "move", "Drag nodes to reposition"),
            ("🗑️ Delete", "delete", "Click to delete nodes/edges")
        ]
        
        for text, value, tooltip in modes:
            rb = tk.Radiobutton(
                panel, text=text, variable=self.mode_var, value=value,
                font=(Config.FONT_FAMILY, 9), bg=Config.PANEL_BG,
                command=self.on_mode_change, anchor='w'
            )
            rb.pack(fill=tk.X, padx=15, pady=2)
            ToolTip(rb, tooltip)
        
        # Graph type
        self.create_section_label(panel, "📊 Graph Type")
        
        self.directed_var = tk.BooleanVar(value=False)
        directed_cb = tk.Checkbutton(
            panel, text="Directed Graph",
            variable=self.directed_var,
            font=(Config.FONT_FAMILY, 9),
            bg=Config.PANEL_BG,
            command=self.toggle_directed
        )
        directed_cb.pack(fill=tk.X, padx=15, pady=5)
        ToolTip(directed_cb, "Toggle between directed and undirected graph")
        
        # Algorithm section
        self.create_section_label(panel, "🧮 Algorithm")
        
        self.algo_var = tk.StringVar(value="A*")
        algorithms = [
            ("Dijkstra", "Guaranteed shortest path"),
            ("A*", "Fast with heuristic"),
            ("BFS", "Unweighted shortest path")
        ]
        
        for algo, tooltip in algorithms:
            rb = tk.Radiobutton(
                panel, text=algo, variable=self.algo_var, value=algo,
                font=(Config.FONT_FAMILY, 9), bg=Config.PANEL_BG, anchor='w'
            )
            rb.pack(fill=tk.X, padx=15, pady=2)
            ToolTip(rb, tooltip)
        
        # Speed control
        self.create_section_label(panel, "⚡ Animation Speed")
        
        speed_frame = tk.Frame(panel, bg=Config.PANEL_BG)
        speed_frame.pack(fill=tk.X, padx=15, pady=5)
        
        self.speed_var = tk.IntVar(value=300)
        speed_scale = tk.Scale(
            speed_frame, from_=50, to=1000, orient=tk.HORIZONTAL,
            variable=self.speed_var, bg=Config.PANEL_BG,
            showvalue=False, command=self.update_speed
        )
        speed_scale.pack(fill=tk.X)
        
        speed_label = tk.Label(
            speed_frame, text="Fast ← → Slow",
            font=(Config.FONT_FAMILY, 8), bg=Config.PANEL_BG
        )
        speed_label.pack()
        
        # Action buttons
        self.create_section_label(panel, "⚙️ Actions")
        
        actions = [
            ("▶️ Visualize Path", self.visualize_path, Config.SUCCESS_COLOR, 
             "Run selected algorithm"),
            ("🔄 Reset Visualization", self.reset_visualization, Config.WARNING_COLOR,
             "Clear algorithm results"),
            ("🧹 Clear Graph", self.clear_graph, Config.DANGER_COLOR,
             "Remove all nodes and edges"),
            ("💾 Save Graph", self.save_graph, Config.BUTTON_COLOR,
             "Save graph to file"),
            ("📂 Load Graph", self.load_graph, Config.BUTTON_COLOR,
             "Load graph from file"),
            ("ℹ️ Help", self.show_help, "#9B59B6",
             "Show instructions")
        ]
        
        for text, command, color, tooltip in actions:
            btn = self.create_button(panel, text, command, color)
            ToolTip(btn, tooltip)
        
        # Legend
        self.create_section_label(panel, "🎨 Legend")
        self.create_legend(panel)
    
    def setup_canvas_panel(self, parent):
        """Setup canvas panel"""
        canvas_frame = tk.Frame(parent, bg="white", relief=tk.SUNKEN, borderwidth=2)
        canvas_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        
        # Canvas
        self.canvas = tk.Canvas(
            canvas_frame,
            width=Config.CANVAS_WIDTH,
            height=Config.CANVAS_HEIGHT,
            bg="white",
            highlightthickness=0
        )
        self.canvas.pack(fill=tk.BOTH, expand=True)
        
        # Canvas bindings
        self.canvas.bind("<Button-1>", self.on_canvas_click)
        self.canvas.bind("<B1-Motion>", self.on_canvas_drag)
        self.canvas.bind("<ButtonRelease-1>", self.on_canvas_release)
        self.canvas.bind("<Button-3>", self.on_canvas_right_click)
        self.canvas.bind("<Motion>", self.on_canvas_motion)
        
        # Instructions overlay
        self.create_canvas_instructions()
    
    def setup_status_bar(self, parent):
        """Setup status bar"""
        self.status_var = tk.StringVar(value="Ready - Click 'Help' for instructions")
        status_bar = tk.Label(
            parent,
            textvariable=self.status_var,
            font=(Config.FONT_FAMILY, 9),
            bg=Config.BUTTON_COLOR,
            fg="white",
            relief=tk.SUNKEN,
            anchor='w',
            padx=10,
            pady=5
        )
        status_bar.pack(fill=tk.X, pady=(10, 0))
    
    def create_section_label(self, parent, text):
        """Create a section label"""
        label = tk.Label(
            parent, text=text,
            font=(Config.FONT_FAMILY, 10, "bold"),
            bg=Config.PANEL_BG,
            fg=Config.BUTTON_COLOR,
            anchor='w'
        )
        label.pack(fill=tk.X, padx=10, pady=(15, 5))
    
    def create_button(self, parent, text, command, bg_color):
        """Create a styled button"""
        btn = tk.Button(
            parent, text=text, command=command,
            font=(Config.FONT_FAMILY, 9, "bold"),
            bg=bg_color, fg="white",
            relief=tk.RAISED, borderwidth=2,
            cursor="hand2", padx=10, pady=5
        )
        btn.pack(fill=tk.X, padx=15, pady=3)
        
        # Hover effect
        btn.bind("<Enter>", lambda e: btn.config(relief=tk.SUNKEN))
        btn.bind("<Leave>", lambda e: btn.config(relief=tk.RAISED))
        
        return btn
    
    def create_legend(self, parent):
        """Create color legend"""
        legend_frame = tk.Frame(parent, bg=Config.PANEL_BG)
        legend_frame.pack(fill=tk.X, padx=15, pady=5)
        
        items = [
            ("Normal", Config.NODE_COLOR),
            ("Start", Config.NODE_START_COLOR),
            ("End", Config.NODE_END_COLOR),
            ("Visited", Config.NODE_VISITED_COLOR),
            ("Frontier", Config.NODE_FRONTIER_COLOR),
            ("Path", Config.NODE_PATH_COLOR)
        ]
        
        for label, color in items:
            item_frame = tk.Frame(legend_frame, bg=Config.PANEL_BG)
            item_frame.pack(fill=tk.X, pady=2)
            
            color_box = tk.Label(
                item_frame, bg=color, width=3,
                relief=tk.RAISED, borderwidth=1
            )
            color_box.pack(side=tk.LEFT, padx=(0, 5))
            
            text_label = tk.Label(
                item_frame, text=label,
                font=(Config.FONT_FAMILY, 8),
                bg=Config.PANEL_BG
            )
            text_label.pack(side=tk.LEFT)
    
    def create_canvas_instructions(self):
        """Create instruction overlay on canvas"""
        self.instruction_id = self.canvas.create_text(
            Config.CANVAS_WIDTH // 2,
            50,
            text="Click to add nodes • Connect nodes to create edges",
            font=(Config.FONT_FAMILY, 12, "italic"),
            fill="#95A5A6",
            tags="instruction"
        )
    
    def update_canvas_instruction(self, text):
        """Update instruction text"""
        self.canvas.itemconfig(self.instruction_id, text=text)
    
    # ==================== Graph Visualization ====================
    
    def draw_node(self, node: GraphNode):
        """Draw a node on the canvas"""
        x, y = node.position.x, node.position.y
        r = Config.NODE_RADIUS
        
        # Determine color
        if node.is_start:
            color = Config.NODE_START_COLOR
        elif node.is_end:
            color = Config.NODE_END_COLOR
        elif node.is_highlighted:
            if hasattr(node, '_path_node'):
                color = Config.NODE_PATH_COLOR
            elif node.visited:
                color = Config.NODE_VISITED_COLOR
            else:
                color = Config.NODE_FRONTIER_COLOR
        elif node.is_selected:
            color = Config.NODE_SELECTED_COLOR
        else:
            color = Config.NODE_COLOR
        
        # Draw circle
        node.canvas_circle = self.canvas.create_oval(
            x - r, y - r, x + r, y + r,
            fill=color,
            outline="#2C3E50",
            width=Config.NODE_BORDER_WIDTH,
            tags=("node", f"node_{node.id}")
        )
        
        # Draw label
        node.canvas_text = self.canvas.create_text(
            x, y,
            text=node.label,
            font=Config.NODE_FONT,
            fill=Config.NODE_TEXT_COLOR,
            tags=("node", f"node_{node.id}")
        )
    
    def draw_edge(self, edge: GraphEdge):
        """Draw an edge on the canvas"""
        x1, y1 = edge.from_node.position.x, edge.from_node.position.y
        x2, y2 = edge.to_node.position.x, edge.to_node.position.y
        
        # Adjust endpoints to node radius
        angle = math.atan2(y2 - y1, x2 - x1)
        x1 += Config.NODE_RADIUS * math.cos(angle)
        y1 += Config.NODE_RADIUS * math.sin(angle)
        x2 -= Config.NODE_RADIUS * math.cos(angle)
        y2 -= Config.NODE_RADIUS * math.sin(angle)
        
        # Determine color
        color = Config.EDGE_SELECTED_COLOR if edge.is_highlighted else Config.EDGE_COLOR
        
        # Draw line
        arrow = tk.LAST if self.graph.directed else None
        edge.canvas_line = self.canvas.create_line(
            x1, y1, x2, y2,
            fill=color,
            width=Config.EDGE_WIDTH,
            arrow=arrow,
            arrowshape=Config.EDGE_ARROW_SHAPE,
            tags=("edge", f"edge_{id(edge)}")
        )
        
        # Draw weight
        mid = edge.get_midpoint()
        
        edge.canvas_weight_bg = self.canvas.create_rectangle(
            mid.x - 15, mid.y - 10,
            mid.x + 15, mid.y + 10,
            fill=Config.WEIGHT_BG_COLOR,
            outline=color,
            width=2,
            tags=("edge", f"edge_{id(edge)}")
        )
        
        edge.canvas_weight_text = self.canvas.create_text(
            mid.x, mid.y,
            text=f"{edge.weight:.1f}",
            font=Config.WEIGHT_FONT,
            fill=Config.WEIGHT_TEXT_COLOR,
            tags=("edge", f"edge_{id(edge)}")
        )
    
    def redraw_graph(self):
        """Redraw entire graph"""
        # Clear canvas
        self.canvas.delete("node")
        self.canvas.delete("edge")
        
        # Draw edges first (so they appear behind nodes)
        for edge in self.graph.edges:
            self.draw_edge(edge)
        
        # Draw nodes
        for node in self.graph.nodes:
            self.draw_node(node)
        
        # Raise instruction to top
        self.canvas.tag_raise("instruction")
    
    def update_node_visual(self, node: GraphNode):
        """Update visual of a single node"""
        if node.canvas_circle:
            self.canvas.delete(f"node_{node.id}")
            self.draw_node(node)
    
    def update_edge_visual(self, edge: GraphEdge):
        """Update visual of a single edge"""
        if edge.canvas_line:
            self.canvas.delete(f"edge_{id(edge)}")
            self.draw_edge(edge)
    
    # ==================== Event Handlers ====================
    
    def on_mode_change(self):
        """Handle mode change"""
        self.mode = self.mode_var.get()
        self.first_node_for_edge = None
        
        # Update instruction
        instructions = {
            "add_node": "Click anywhere to add a new node",
            "add_edge": "Click two nodes to connect them with an edge",
            "set_start": "Click a node to set it as the start point",
            "set_end": "Click a node to set it as the end point",
            "move": "Drag nodes to reposition them",
            "delete": "Click on nodes or edges to delete them"
        }
        
        self.update_canvas_instruction(instructions.get(self.mode, ""))
        self.status_var.set(f"Mode: {instructions.get(self.mode, '')}")
    
    def on_canvas_click(self, event):
        """Handle canvas click"""
        if self.is_animating:
            return
        
        point = Point(event.x, event.y)
        clicked_node = self.find_node_at_point(point)
        clicked_edge = self.find_edge_at_point(point)
        
        if self.mode == "add_node":
            if not clicked_node:
                self.add_node_at_point(point)
        
        elif self.mode == "add_edge":
            if clicked_node:
                self.handle_edge_creation(clicked_node)
        
        elif self.mode == "set_start":
            if clicked_node:
                self.set_start_node(clicked_node)
        
        elif self.mode == "set_end":
            if clicked_node:
                self.set_end_node(clicked_node)
        
        elif self.mode == "delete":
            if clicked_node:
                self.delete_node(clicked_node)
            elif clicked_edge:
                self.delete_edge(clicked_edge)
        
        elif self.mode == "move":
            if clicked_node:
                self.dragging_node = clicked_node
                self.drag_offset = Point(
                    clicked_node.position.x - event.x,
                    clicked_node.position.y - event.y
                )
    
    def on_canvas_drag(self, event):
        """Handle canvas drag"""
        if self.mode == "move" and self.dragging_node:
            self.dragging_node.position.x = event.x + self.drag_offset.x
            self.dragging_node.position.y = event.y + self.drag_offset.y
            self.redraw_graph()
    
    def on_canvas_release(self, event):
        """Handle mouse release"""
        self.dragging_node = None
    
    def on_canvas_right_click(self, event):
        """Handle right click (edit edge weight)"""
        point = Point(event.x, event.y)
        clicked_edge = self.find_edge_at_point(point)
        
        if clicked_edge:
            self.edit_edge_weight(clicked_edge)
    
    def on_canvas_motion(self, event):
        """Handle mouse motion (for cursor changes)"""
        point = Point(event.x, event.y)
        
        if self.mode == "move":
            if self.find_node_at_point(point):
                self.canvas.config(cursor="hand2")
            else:
                self.canvas.config(cursor="")
        elif self.mode == "delete":
            if self.find_node_at_point(point) or self.find_edge_at_point(point):
                self.canvas.config(cursor="X_cursor")
            else:
                self.canvas.config(cursor="")
        else:
            self.canvas.config(cursor="")
    
    # ==================== Graph Operations ====================
    
    def find_node_at_point(self, point: Point) -> Optional[GraphNode]:
        """Find node at given point"""
        for node in self.graph.nodes:
            if node.contains_point(point):
                return node
        return None
    
    def find_edge_at_point(self, point: Point) -> Optional[GraphEdge]:
        """Find edge at given point"""
        for edge in self.graph.edges:
            if edge.contains_point(point):
                return edge
        return None
    
    def add_node_at_point(self, point: Point):
        """Add a new node at the given point"""
        # Check if too close to existing nodes
        for node in self.graph.nodes:
            if node.position.distance_to(point) < Config.NODE_RADIUS * 2:
                self.status_var.set("Too close to existing node!")
                return
        
        # Create new node
        label = simpledialog.askstring(
            "Node Label",
            "Enter node label:",
            initialvalue=str(len(self.graph.nodes))
        )
        
        if label is not None:
            node = GraphNode(point, label)
            self.graph.add_node(node)
            self.draw_node(node)
            self.status_var.set(f"Node '{label}' added")
    
    def handle_edge_creation(self, node: GraphNode):
        """Handle edge creation between two nodes"""
        if not self.first_node_for_edge:
            self.first_node_for_edge = node
            node.is_selected = True
            self.update_node_visual(node)
            self.status_var.set(f"First node selected: {node.label}. Click another node.")
        else:
            if self.first_node_for_edge != node:
                # Ask for weight
                weight = simpledialog.askfloat(
                    "Edge Weight",
                    f"Enter weight for edge {self.first_node_for_edge.label} → {node.label}:",
                    initialvalue=1.0,
                    minvalue=0.1
                )
                
                if weight is not None:
                    edge = self.graph.add_edge(self.first_node_for_edge, node, weight)
                    if edge:
                        self.draw_edge(edge)
                        self.status_var.set(f"Edge created: {self.first_node_for_edge.label} → {node.label}")
                    else:
                        self.status_var.set("Edge already exists!")
            
            # Reset selection
            self.first_node_for_edge.is_selected = False
            self.update_node_visual(self.first_node_for_edge)
            self.first_node_for_edge = None
    
    def set_start_node(self, node: GraphNode):
        """Set start node"""
        if self.graph.start_node:
            self.graph.start_node.is_start = False
            self.update_node_visual(self.graph.start_node)
        
        node.is_start = True
        self.graph.start_node = node
        self.update_node_visual(node)
        self.status_var.set(f"Start node set: {node.label}")
    
    def set_end_node(self, node: GraphNode):
        """Set end node"""
        if self.graph.end_node:
            self.graph.end_node.is_end = False
            self.update_node_visual(self.graph.end_node)
        
        node.is_end = True
        self.graph.end_node = node
        self.update_node_visual(node)
        self.status_var.set(f"End node set: {node.label}")
    
    def delete_node(self, node: GraphNode):
        """Delete a node"""
        if messagebox.askyesno("Confirm Delete", f"Delete node '{node.label}'?"):
            self.graph.remove_node(node)
            self.redraw_graph()
            self.status_var.set(f"Node '{node.label}' deleted")
    
    def delete_edge(self, edge: GraphEdge):
        """Delete an edge"""
        if messagebox.askyesno("Confirm Delete", 
                              f"Delete edge {edge.from_node.label} → {edge.to_node.label}?"):
            self.graph.remove_edge(edge)
            self.redraw_graph()
            self.status_var.set("Edge deleted")
    
    def edit_edge_weight(self, edge: GraphEdge):
        """Edit edge weight"""
        new_weight = simpledialog.askfloat(
            "Edit Weight",
            f"Enter new weight for edge {edge.from_node.label} → {edge.to_node.label}:",
            initialvalue=edge.weight,
            minvalue=0.1
        )
        
        if new_weight is not None:
            edge.weight = new_weight
            self.update_edge_visual(edge)
            self.status_var.set(f"Edge weight updated to {new_weight}")
    
    def toggle_directed(self):
        """Toggle directed/undirected graph"""
        self.graph.directed = self.directed_var.get()
        self.redraw_graph()
        graph_type = "directed" if self.graph.directed else "undirected"
        self.status_var.set(f"Graph is now {graph_type}")
    
    # ==================== Algorithm Visualization ====================
    
    def visualize_path(self):
        """Visualize shortest path"""
        if self.is_animating:
            return
        
        if not self.graph.start_node:
            messagebox.showwarning("Missing Start", "Please set a start node!")
            return
        
        if not self.graph.end_node:
            messagebox.showwarning("Missing End", "Please set an end node!")
            return
        
        if len(self.graph.nodes) < 2:
            messagebox.showwarning("Not Enough Nodes", "Add more nodes to the graph!")
            return
        
        self.reset_visualization()
        self.is_animating = True
        
        # Select algorithm
        algo = self.algo_var.get()
        if algo == "Dijkstra":
            algo_func = PathfindingAlgorithms.dijkstra
        elif algo == "A*":
            algo_func = PathfindingAlgorithms.a_star
        else:
            algo_func = PathfindingAlgorithms.bfs
        
        self.status_var.set(f"Running {algo}...")
        
        # Run algorithm
        self.visited_nodes = []
        self.path_nodes = None
        
        def callback(event_type, node):
            """Callback for algorithm visualization"""
            self.visited_nodes.append((event_type, node))
        
        path, _ = algo_func(self.graph, self.graph.start_node, self.graph.end_node, callback)
        self.path_nodes = path
        
        # Animate
        self.animate_step(0)
    
    def animate_step(self, index):
        """Animate a single step"""
        if index < len(self.visited_nodes):
            event_type, node = self.visited_nodes[index]
            node.is_highlighted = True
            self.update_node_visual(node)
            
            # Schedule next step
            self.root.after(self.animation_speed, lambda: self.animate_step(index + 1))
        else:
            # Animation complete, show path
            self.show_final_path()
    
    def show_final_path(self):
        """Show the final path"""
        if self.path_nodes:
            # Highlight path nodes
            for node in self.path_nodes:
                node._path_node = True
                node.is_highlighted = True
                self.update_node_visual(node)
            
            # Highlight path edges
            for i in range(len(self.path_nodes) - 1):
                from_node = self.path_nodes[i]
                to_node = self.path_nodes[i + 1]
                
                # Find edge
                for edge in self.graph.edges:
                    if ((edge.from_node == from_node and edge.to_node == to_node) or
                        (not self.graph.directed and 
                         edge.from_node == to_node and edge.to_node == from_node)):
                        edge.is_highlighted = True
                        self.update_edge_visual(edge)
                        break
            
            path_length = sum(
                edge.weight for edge in self.graph.edges
                if edge.is_highlighted
            )
            
            self.status_var.set(
                f"Path found! Length: {path_length:.1f}, Nodes: {len(self.path_nodes)}"
            )
        else:
            self.status_var.set("No path found!")
            messagebox.showinfo("No Path", "No path exists between start and end nodes!")
        
        self.is_animating = False
    
    def reset_visualization(self):
        """Reset visualization"""
        self.graph.reset_algorithm_data()
        
        for node in self.graph.nodes:
            if hasattr(node, '_path_node'):
                delattr(node, '_path_node')
        
        self.redraw_graph()
        self.status_var.set("Visualization reset")
    
    def clear_graph(self):
        """Clear entire graph"""
        if len(self.graph.nodes) > 0:
            if messagebox.askyesno("Confirm Clear", "Clear entire graph?"):
                self.graph.clear()
                self.canvas.delete("node")
                self.canvas.delete("edge")
                self.status_var.set("Graph cleared")
        else:
            self.status_var.set("Graph is already empty")
    
    def update_speed(self, value):
        """Update animation speed"""
        self.animation_speed = int(value)
    
    # ==================== Save/Load ====================
    
    def save_graph(self):
        """Save graph to file"""
        if len(self.graph.nodes) == 0:
            messagebox.showwarning("Empty Graph", "Nothing to save!")
            return
        
        filename = filedialog.asksaveasfilename(
            defaultextension=".json",
            filetypes=[("JSON files", "*.json"), ("All files", "*.*")],
            title="Save Graph"
        )
        
        if filename:
            try:
                with open(filename, 'w') as f:
                    json.dump(self.graph.to_dict(), f, indent=2)
                self.status_var.set(f"Graph saved to {filename}")
                messagebox.showinfo("Success", "Graph saved successfully!")
            except Exception as e:
                messagebox.showerror("Error", f"Failed to save: {str(e)}")
    
    def load_graph(self):
        """Load graph from file"""
        filename = filedialog.askopenfilename(
            filetypes=[("JSON files", "*.json"), ("All files", "*.*")],
            title="Load Graph"
        )
        
        if filename:
            try:
                with open(filename, 'r') as f:
                    data = json.load(f)
                
                self.graph = Graph.from_dict(data)
                self.directed_var.set(self.graph.directed)
                self.redraw_graph()
                self.status_var.set(f"Graph loaded from {filename}")
                messagebox.showinfo("Success", "Graph loaded successfully!")
            except Exception as e:
                messagebox.showerror("Error", f"Failed to load: {str(e)}")
    
    # ==================== Help ====================
    
    def show_welcome_dialog(self):
        """Show welcome dialog on startup"""
        welcome_text = """
Welcome to Interactive Graph Visualizer! 🌐

This application helps you understand pathfinding algorithms
through interactive visualization.

Quick Start:
1. Add nodes by clicking on canvas
2. Connect nodes to create edges
3. Set start and end points
4. Choose an algorithm and visualize!

Click 'Help' button anytime for detailed instructions.
        """
        
        # Create custom dialog
        dialog = tk.Toplevel(self.root)
        dialog.title("Welcome")
        dialog.configure(bg=Config.BG_COLOR)
        dialog.resizable(False, False)
        
        # Center dialog
        dialog.update_idletasks()
        x = (dialog.winfo_screenwidth() // 2) - 200
        y = (dialog.winfo_screenheight() // 2) - 150
        dialog.geometry(f"400x300+{x}+{y}")
        
        # Content
        text_label = tk.Label(
            dialog, text=welcome_text,
            font=(Config.FONT_FAMILY, 10),
            bg=Config.BG_COLOR,
            justify='left',
            padx=20, pady=20
        )
        text_label.pack(expand=True, fill=tk.BOTH)
        
        # OK button
        ok_btn = tk.Button(
            dialog, text="Let's Get Started!",
            command=dialog.destroy,
            font=Config.BUTTON_FONT,
            bg=Config.SUCCESS_COLOR,
            fg="white",
            padx=20, pady=10,
            cursor="hand2"
        )
        ok_btn.pack(pady=(0, 20))
        
        dialog.transient(self.root)
        dialog.grab_set()
    
    def show_help(self):
        """Show help dialog"""
        help_text = """
📚 INTERACTIVE GRAPH VISUALIZER - HELP

═══════════════════════════════════════════════

🎨 EDIT MODES:

➕ Add Node
   • Click anywhere on canvas to add a new node
   • Enter a label for the node

🔗 Add Edge
   • Click first node, then click second node
   • Enter weight for the edge
   • Creates connection between nodes

🏁 Set Start
   • Click any node to mark it as start point (green)

🎯 Set End
   • Click any node to mark it as end point (red)

↔️ Move Node
   • Drag nodes to reposition them
   • All connected edges update automatically

🗑️ Delete
   • Click nodes or edges to delete them
   • Confirmation required

═══════════════════════════════════════════════

🧮 ALGORITHMS:

Dijkstra
   • Finds guaranteed shortest path
   • Works with weighted edges
   • Explores nodes by distance

A* (A-Star)
   • Fast pathfinding with heuristic
   • Uses Euclidean distance estimation
   • Optimal for spatial graphs

BFS (Breadth-First Search)
   • Finds shortest path by hop count
   • Ignores edge weights
   • Good for unweighted graphs

═══════════════════════════════════════════════

💡 TIPS:

• Right-click on edges to edit weights
• Use directed graphs for one-way connections
• Adjust animation speed for better visualization
• Save your graphs for later use
• Blue nodes = visited, Purple = frontier, Orange = path

═══════════════════════════════════════════════

⌨️ WORKFLOW:

1. Select "Add Node" and create nodes
2. Select "Add Edge" and connect nodes
3. Select "Set Start" and click a node
4. Select "Set End" and click another node
5. Choose algorithm (A* recommended)
6. Click "Visualize Path"
7. Watch the algorithm find the shortest path!

═══════════════════════════════════════════════

Happy Pathfinding! 🚀
        """
        
        # Create help window
        help_window = tk.Toplevel(self.root)
        help_window.title("Help - Graph Visualizer")
        help_window.configure(bg=Config.BG_COLOR)
        
        # Create scrollable text
        frame = tk.Frame(help_window, bg=Config.BG_COLOR)
        frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        scrollbar = tk.Scrollbar(frame)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        
        text_widget = tk.Text(
            frame,
            font=(Config.FONT_FAMILY, 9),
            bg="white",
            fg=Config.TEXT_COLOR,
            wrap=tk.WORD,
            yscrollcommand=scrollbar.set,
            width=70,
            height=35
        )
        text_widget.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        
        scrollbar.config(command=text_widget.yview)
        
        text_widget.insert('1.0', help_text)
        text_widget.config(state=tk.DISABLED)
        
        # Close button
        close_btn = tk.Button(
            help_window,
            text="Close",
            command=help_window.destroy,
            font=Config.BUTTON_FONT,
            bg=Config.BUTTON_COLOR,
            fg="white",
            padx=20,
            pady=5,
            cursor="hand2"
        )
        close_btn.pack(pady=(0, 10))


# ==================== Main Entry Point ====================

def main():
    """Main entry point"""
    root = tk.Tk()
    app = GraphVisualizer(root)
    
    # Center window
    root.update_idletasks()
    width = root.winfo_width()
    height = root.winfo_height()
    x = (root.winfo_screenwidth() // 2) - (width // 2)
    y = (root.winfo_screenheight() // 2) - (height // 2)
    root.geometry(f'+{x}+{y}')
    
    root.mainloop()


if __name__ == "__main__":
    main()