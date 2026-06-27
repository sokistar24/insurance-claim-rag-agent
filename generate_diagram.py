"""
generate_diagram.py

Produces the workflow diagram for the Insurance Claims RAG Multi-Agent System,
using the same create_diagram helper style as the course example. Positions are
laid out for this system's nodes (orchestrator, four worker agents, their tools,
the two vector stores, and the access-controlled database).
"""

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from matplotlib.patches import FancyArrowPatch


def create_diagram(title, nodes, edges, pos, node_types=None):
    graph = nx.DiGraph()
    graph.add_nodes_from(nodes)
    graph.add_edges_from(edges)
    if node_types is None:
        node_types = {n: 'agent' for n in nodes}

    plt.figure(figsize=(17, 12))
    plt.title(title, fontsize=17, fontweight='bold', pad=20)

    colors, shapes, sizes = [], [], []
    for n in nodes:
        t = node_types.get(n, 'agent')
        if t == 'agent':
            colors.append("#6495ED"); shapes.append('o'); sizes.append(3200)
        elif t == 'tool':
            colors.append("#FFD700"); shapes.append('s'); sizes.append(2700)
        elif t == 'user':
            colors.append("#FF6347"); shapes.append('d'); sizes.append(2600)
        elif t == 'data':
            colors.append("#90EE90"); shapes.append('h'); sizes.append(3000)
        elif t == 'rag':
            colors.append("#C39BD3"); shapes.append('p'); sizes.append(3000)
        else:
            colors.append("#C0C0C0"); shapes.append('p'); sizes.append(2400)

    for i, n in enumerate(nodes):
        nx.draw_networkx_nodes(graph, pos, nodelist=[n], node_color=[colors[i]],
                               node_shape=shapes[i], node_size=sizes[i],
                               edgecolors='black', linewidths=1.5, alpha=0.9)

    for n, (x, y) in pos.items():
        plt.text(x, y, n, fontsize=8.5, ha='center', va='center', fontweight='bold',
                 bbox=dict(facecolor='white', alpha=0.85, edgecolor='lightgray',
                           boxstyle='round,pad=0.35'), zorder=5)

    cx = sum(pos[n][0] for n in pos) / len(pos)
    cy = sum(pos[n][1] for n in pos) / len(pos)
    for e in edges:
        sp, ep = pos[e[0]], pos[e[1]]
        dx, dy = ep[0]-sp[0], ep[1]-sp[1]
        dist = np.sqrt(dx*dx + dy*dy)
        dxn, dyn = (dx/dist, dy/dist) if dist > 0 else (0, 0)
        off = 0.5
        sa = (sp[0]+off*dxn, sp[1]+off*dyn)
        ea = (ep[0]-off*dxn, ep[1]-off*dyn)
        mx, my = (sa[0]+ea[0])/2, (sa[1]+ea[1])/2
        if abs(mx-cx) > abs(my-cy):
            rad = 0.1 if my > cy else -0.1
        else:
            rad = 0.1 if mx > cx else -0.1
        plt.gca().add_patch(FancyArrowPatch(
            sa, ea, connectionstyle=f"arc3,rad={rad}", arrowstyle='-|>',
            mutation_scale=16, linewidth=1.4, color='black', alpha=0.8, zorder=10))

    legend = [
        plt.Line2D([0], [0], marker='o', color='w', markerfacecolor="#6495ED", markersize=14, label='Agent'),
        plt.Line2D([0], [0], marker='s', color='w', markerfacecolor="#FFD700", markersize=14, label='Tool'),
        plt.Line2D([0], [0], marker='p', color='w', markerfacecolor="#C39BD3", markersize=14, label='Vector store (RAG)'),
        plt.Line2D([0], [0], marker='d', color='w', markerfacecolor="#FF6347", markersize=14, label='Input'),
        plt.Line2D([0], [0], marker='h', color='w', markerfacecolor="#90EE90", markersize=14, label='Database'),
    ]
    plt.legend(handles=legend, loc='upper right', fontsize=11)
    plt.axis("off")
    plt.tight_layout()
    fname = title.replace(' ', '_').replace(':', '') + '.png'
    plt.savefig(fname, dpi=300, bbox_inches='tight')
    print(f"Diagram saved as: {fname}")
    plt.close()


def build():
    nodes = [
        "Claim / Complaint\nInput",
        "Enhanced\nOrchestrator",
        "Claim Processing\nAgent",
        "Customer Service\nAgent",
        "Medical Review\nAgent",
        "Fraud Detection\nAgent",
        "process_new_claim",
        "find_similar_claims",
        "search_knowledge_base",
        "submit_complaint /\nrespond_to_complaint",
        "check_claim_for_fraud",
        "retrieve_claim_history /\nget_claim_details",
        "VectorClaimSearch\n(TF-IDF + cosine)",
        "VectorKnowledgeBase\n(TF-IDF + cosine)",
        "Access-Controlled\nDatabase",
    ]

    node_types = {
        "Claim / Complaint\nInput": "user",
        "Enhanced\nOrchestrator": "agent",
        "Claim Processing\nAgent": "agent",
        "Customer Service\nAgent": "agent",
        "Medical Review\nAgent": "agent",
        "Fraud Detection\nAgent": "agent",
        "process_new_claim": "tool",
        "find_similar_claims": "tool",
        "search_knowledge_base": "tool",
        "submit_complaint /\nrespond_to_complaint": "tool",
        "check_claim_for_fraud": "tool",
        "retrieve_claim_history /\nget_claim_details": "tool",
        "VectorClaimSearch\n(TF-IDF + cosine)": "rag",
        "VectorKnowledgeBase\n(TF-IDF + cosine)": "rag",
        "Access-Controlled\nDatabase": "data",
    }

    H, V = 1.7, 1.0
    pos = {
        "Claim / Complaint\nInput":   (4.0*H,  5.2*V),
        "Enhanced\nOrchestrator":     (4.0*H,  3.6*V),
        "Claim Processing\nAgent":    (0.7*H,  1.8*V),
        "Customer Service\nAgent":    (2.9*H,  1.8*V),
        "Medical Review\nAgent":      (5.1*H,  1.8*V),
        "Fraud Detection\nAgent":     (7.3*H,  1.8*V),
        "process_new_claim":                          (0.2*H,  0.2*V),
        "find_similar_claims":                        (1.6*H,  0.2*V),
        "search_knowledge_base":                      (3.2*H,  0.2*V),
        "submit_complaint /\nrespond_to_complaint":   (2.6*H, -0.9*V),
        "check_claim_for_fraud":                      (7.3*H,  0.2*V),
        "retrieve_claim_history /\nget_claim_details":(5.4*H,  0.2*V),
        "VectorClaimSearch\n(TF-IDF + cosine)":       (1.4*H, -2.1*V),
        "VectorKnowledgeBase\n(TF-IDF + cosine)":     (6.4*H, -2.1*V),
        "Access-Controlled\nDatabase":                (4.0*H, -3.0*V),
    }

    edges = [
        ("Claim / Complaint\nInput", "Enhanced\nOrchestrator"),
        ("Enhanced\nOrchestrator", "Claim / Complaint\nInput"),
        # Orchestrator manages four agents
        ("Enhanced\nOrchestrator", "Claim Processing\nAgent"),
        ("Enhanced\nOrchestrator", "Customer Service\nAgent"),
        ("Enhanced\nOrchestrator", "Medical Review\nAgent"),
        ("Enhanced\nOrchestrator", "Fraud Detection\nAgent"),
        # Agents -> tools
        ("Claim Processing\nAgent", "process_new_claim"),
        ("Claim Processing\nAgent", "find_similar_claims"),
        ("Claim Processing\nAgent", "search_knowledge_base"),
        ("Customer Service\nAgent", "submit_complaint /\nrespond_to_complaint"),
        ("Customer Service\nAgent", "retrieve_claim_history /\nget_claim_details"),
        ("Customer Service\nAgent", "search_knowledge_base"),
        ("Medical Review\nAgent", "find_similar_claims"),
        ("Medical Review\nAgent", "search_knowledge_base"),
        ("Fraud Detection\nAgent", "check_claim_for_fraud"),
        ("Fraud Detection\nAgent", "retrieve_claim_history /\nget_claim_details"),
        # Tools -> vector stores (RAG)
        ("find_similar_claims", "VectorClaimSearch\n(TF-IDF + cosine)"),
        ("check_claim_for_fraud", "VectorClaimSearch\n(TF-IDF + cosine)"),
        ("search_knowledge_base", "VectorKnowledgeBase\n(TF-IDF + cosine)"),
        # Tools / stores -> database
        ("process_new_claim", "Access-Controlled\nDatabase"),
        ("submit_complaint /\nrespond_to_complaint", "Access-Controlled\nDatabase"),
        ("retrieve_claim_history /\nget_claim_details", "Access-Controlled\nDatabase"),
        ("VectorClaimSearch\n(TF-IDF + cosine)", "Access-Controlled\nDatabase"),
        ("VectorKnowledgeBase\n(TF-IDF + cosine)", "Access-Controlled\nDatabase"),
    ]

    create_diagram("Insurance Claims RAG Multi-Agent System",
                   nodes, edges, pos, node_types)


if __name__ == "__main__":
    build()
