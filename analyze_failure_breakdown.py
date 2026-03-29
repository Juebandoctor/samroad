import json
import os
import pickle
from argparse import ArgumentParser

import numpy as np
import scipy
import torch

from utils import load_config
from dataset import cityscale_data_partition, spacenet_data_partition, read_rgb_img, get_patch_info_one_img
from inferencer import infer_one_img
from model import SAMRoad
import graph_utils


def build_arg_parser():
    parser = ArgumentParser(description="Analyze boundary-region node miss vs edge disconnect for SAM-Road.")
    parser.add_argument("--config", required=True, help="Path to config yaml.")
    parser.add_argument("--checkpoint", required=True, help="Path to checkpoint.")
    parser.add_argument("--device", default="cuda", help="cuda or cpu")
    parser.add_argument("--boundary_band", type=int, default=16, help="Half-width of the boundary band in pixels.")
    parser.add_argument("--node_match_radius", type=float, default=None, help="GT/pred node matching radius in pixels.")
    parser.add_argument("--max_images", type=int, default=None, help="Optional limit on number of images.")
    parser.add_argument("--image_ids", default=None, help="Comma-separated explicit image ids to analyze.")
    parser.add_argument("--output_json", default=None, help="Optional path to save JSON metrics.")
    return parser


def get_dataset_spec(config):
    if config.DATASET == 'cityscale':
        _, _, test_img_indices = cityscale_data_partition()
        rgb_pattern = './cityscale/20cities/region_{}_sat.png'
        gt_candidates = [
            './cityscale/20cities/region_{}_graph_gt.pickle',
            './cityscale/20cities/region_{}_refine_gt_graph.p',
        ]
        coord_transform = lambda v: v[:, ::-1]
    elif config.DATASET == 'spacenet':
        _, _, test_img_indices = spacenet_data_partition()
        rgb_pattern = './spacenet/RGB_1.0_meter/{}__rgb.png'
        gt_candidates = ['./spacenet/RGB_1.0_meter/{}__gt_graph.p']
        coord_transform = lambda v: np.stack([v[:, 1], 400 - v[:, 0]], axis=1)
    else:
        raise ValueError(f'Unsupported dataset {config.DATASET}')
    return test_img_indices, rgb_pattern, gt_candidates, coord_transform


def resolve_graph_path(candidates, image_id):
    for pattern in candidates:
        path = pattern.format(image_id)
        if os.path.exists(path):
            return path
    raise FileNotFoundError(f'Cannot find GT graph for {image_id} from candidates: {candidates}')


def load_gt_subdivided_graph(graph_path, coord_transform, subdivide_resolution=4.0):
    gt_graph = pickle.load(open(graph_path, 'rb'))
    igraph = graph_utils.igraph_from_adj_dict(gt_graph, coord_transform)
    subdivided = graph_utils.subdivide_graph(igraph, resolution=subdivide_resolution)
    gt_points_xy = np.array(subdivided.vs['point'], dtype=np.float32)
    gt_edges = np.array(subdivided.get_edgelist(), dtype=np.int32).reshape(-1, 2)
    return gt_points_xy, gt_edges


def get_internal_seam_positions(image_size, config):
    patch_info = get_patch_info_one_img(
        0,
        image_size,
        config.SAMPLE_MARGIN,
        config.PATCH_SIZE,
        config.INFER_PATCHES_PER_EDGE,
    )
    seam_x = sorted({
        pos
        for _, (x0, _), (x1, _) in patch_info
        for pos in (x0, x1)
        if 0 < pos < image_size
    })
    seam_y = sorted({
        pos
        for _, (_, y0), (_, y1) in patch_info
        for pos in (y0, y1)
        if 0 < pos < image_size
    })
    return np.array(seam_x, dtype=np.float32), np.array(seam_y, dtype=np.float32)


def point_is_in_boundary_band(points_xy, seam_x, seam_y, band):
    points_xy = np.asarray(points_xy, dtype=np.float32)
    if points_xy.shape[0] == 0:
        return np.zeros((0, ), dtype=bool)

    in_x_band = np.zeros((points_xy.shape[0], ), dtype=bool)
    in_y_band = np.zeros((points_xy.shape[0], ), dtype=bool)
    if seam_x.shape[0] > 0:
        in_x_band = np.min(np.abs(points_xy[:, 0:1] - seam_x[np.newaxis, :]), axis=1) <= band
    if seam_y.shape[0] > 0:
        in_y_band = np.min(np.abs(points_xy[:, 1:2] - seam_y[np.newaxis, :]), axis=1) <= band
    return np.logical_or(in_x_band, in_y_band)


def match_nodes(gt_points_xy, pred_points_xy, radius):
    gt_points_xy = np.asarray(gt_points_xy, dtype=np.float32)
    pred_points_xy = np.asarray(pred_points_xy, dtype=np.float32)
    if gt_points_xy.shape[0] == 0:
        return np.zeros((0, ), dtype=np.int32)
    if pred_points_xy.shape[0] == 0:
        return -np.ones((gt_points_xy.shape[0], ), dtype=np.int32)

    tree = scipy.spatial.KDTree(pred_points_xy)
    dist, idx = tree.query(gt_points_xy, k=1, distance_upper_bound=radius)
    matched = np.where(np.isfinite(dist) & (idx < pred_points_xy.shape[0]), idx, -1)
    return matched.astype(np.int32)


def aggregate_counts(per_image_metrics):
    aggregate = {
        'image_count': len(per_image_metrics),
        'pred_node_count': 0,
        'pred_edge_count': 0,
        'gt_node_count': 0,
        'gt_boundary_node_count': 0,
        'gt_boundary_node_matched': 0,
        'gt_edge_count': 0,
        'gt_boundary_edge_count': 0,
        'gt_boundary_edge_with_matched_nodes': 0,
        'gt_boundary_edge_recalled': 0,
        'gt_boundary_edge_disconnect': 0,
        'gt_boundary_edge_missing_due_to_node_miss': 0,
    }
    for metrics in per_image_metrics:
        for key in aggregate.keys():
            if key == 'image_count':
                continue
            aggregate[key] += metrics.get(key, 0)

    boundary_node_total = max(aggregate['gt_boundary_node_count'], 1)
    boundary_edge_total = max(aggregate['gt_boundary_edge_count'], 1)
    conditional_edge_total = max(aggregate['gt_boundary_edge_with_matched_nodes'], 1)
    aggregate['boundary_node_recall'] = aggregate['gt_boundary_node_matched'] / boundary_node_total
    aggregate['boundary_edge_recall'] = aggregate['gt_boundary_edge_recalled'] / boundary_edge_total
    aggregate['boundary_edge_disconnect_rate'] = aggregate['gt_boundary_edge_disconnect'] / boundary_edge_total
    aggregate['boundary_edge_missing_due_to_node_miss_rate'] = aggregate['gt_boundary_edge_missing_due_to_node_miss'] / boundary_edge_total
    aggregate['conditional_boundary_edge_recall'] = aggregate['gt_boundary_edge_recalled'] / conditional_edge_total
    return aggregate


def main():
    args = build_arg_parser().parse_args()
    config = load_config(args.config)
    node_match_radius = float(args.node_match_radius) if args.node_match_radius is not None else float(config.ROAD_NMS_RADIUS)

    # Build eval model.
    device = torch.device("cuda") if args.device == "cuda" else torch.device("cpu")
    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.enabled = True
    net = SAMRoad(config)

    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    print(f'##### Loading Trained CKPT {args.checkpoint} #####')
    net.load_state_dict(checkpoint["state_dict"], strict=True)
    net.eval()
    net.to(device)

    test_img_indices, rgb_pattern, gt_candidates, coord_transform = get_dataset_spec(config)
    if args.image_ids:
        selected_ids = [x.strip() for x in args.image_ids.split(',') if x.strip()]
        test_img_indices = selected_ids
    if args.max_images is not None:
        test_img_indices = test_img_indices[:args.max_images]

    per_image_metrics = []

    for img_id in test_img_indices:
        img = read_rgb_img(rgb_pattern.format(img_id))
        image_size = img.shape[0]
        seam_x, seam_y = get_internal_seam_positions(image_size, config)
        pred_nodes_rc, pred_edges, _, _ = infer_one_img(net, img, config, device=args.device)
        pred_nodes_xy = pred_nodes_rc[:, ::-1] if pred_nodes_rc.shape[0] > 0 else np.zeros((0, 2), dtype=np.float32)

        graph_path = resolve_graph_path(gt_candidates, img_id)
        gt_points_xy, gt_edges = load_gt_subdivided_graph(graph_path, coord_transform)
        gt_boundary_node_mask = point_is_in_boundary_band(gt_points_xy, seam_x, seam_y, args.boundary_band)
        gt_matched_pred_idx = match_nodes(gt_points_xy, pred_nodes_xy, node_match_radius)

        gt_boundary_edge_count = 0
        gt_boundary_edge_with_matched_nodes = 0
        gt_boundary_edge_recalled = 0
        gt_boundary_edge_disconnect = 0
        gt_boundary_edge_missing_due_to_node_miss = 0

        pred_edge_set = {tuple(sorted((int(src), int(dst)))) for src, dst in np.asarray(pred_edges).reshape(-1, 2)}

        if gt_edges.shape[0] > 0:
            edge_midpoints = 0.5 * (gt_points_xy[gt_edges[:, 0]] + gt_points_xy[gt_edges[:, 1]])
            gt_boundary_midpoint_mask = point_is_in_boundary_band(edge_midpoints, seam_x, seam_y, args.boundary_band)
            gt_boundary_edge_mask = (
                gt_boundary_midpoint_mask |
                gt_boundary_node_mask[gt_edges[:, 0]] |
                gt_boundary_node_mask[gt_edges[:, 1]]
            )
            boundary_edge_indices = np.where(gt_boundary_edge_mask)[0]
            gt_boundary_edge_count = int(boundary_edge_indices.shape[0])

            for edge_idx in boundary_edge_indices:
                src_gt, dst_gt = gt_edges[edge_idx]
                src_pred = int(gt_matched_pred_idx[src_gt])
                dst_pred = int(gt_matched_pred_idx[dst_gt])
                if src_pred < 0 or dst_pred < 0:
                    gt_boundary_edge_missing_due_to_node_miss += 1
                    continue

                gt_boundary_edge_with_matched_nodes += 1
                if tuple(sorted((src_pred, dst_pred))) in pred_edge_set:
                    gt_boundary_edge_recalled += 1
                else:
                    gt_boundary_edge_disconnect += 1

        metrics = {
            'image_id': img_id,
            'pred_node_count': int(pred_nodes_xy.shape[0]),
            'pred_edge_count': int(np.asarray(pred_edges).reshape(-1, 2).shape[0]),
            'gt_node_count': int(gt_points_xy.shape[0]),
            'gt_boundary_node_count': int(np.sum(gt_boundary_node_mask)),
            'gt_boundary_node_matched': int(np.sum((gt_matched_pred_idx >= 0) & gt_boundary_node_mask)),
            'gt_edge_count': int(gt_edges.shape[0]),
            'gt_boundary_edge_count': gt_boundary_edge_count,
            'gt_boundary_edge_with_matched_nodes': gt_boundary_edge_with_matched_nodes,
            'gt_boundary_edge_recalled': gt_boundary_edge_recalled,
            'gt_boundary_edge_disconnect': gt_boundary_edge_disconnect,
            'gt_boundary_edge_missing_due_to_node_miss': gt_boundary_edge_missing_due_to_node_miss,
            'seam_x_count': int(seam_x.shape[0]),
            'seam_y_count': int(seam_y.shape[0]),
            'boundary_node_fraction': float(np.mean(gt_boundary_node_mask.astype(np.float32))) if gt_points_xy.shape[0] > 0 else 0.0,
        }
        metrics['boundary_node_recall'] = (
            metrics['gt_boundary_node_matched'] / max(metrics['gt_boundary_node_count'], 1)
        )
        metrics['boundary_edge_recall'] = (
            metrics['gt_boundary_edge_recalled'] / max(metrics['gt_boundary_edge_count'], 1)
        )
        metrics['conditional_boundary_edge_recall'] = (
            metrics['gt_boundary_edge_recalled'] / max(metrics['gt_boundary_edge_with_matched_nodes'], 1)
        )
        per_image_metrics.append(metrics)
        print(json.dumps(metrics, ensure_ascii=False))

    aggregate = aggregate_counts(per_image_metrics)
    report = {
        'config': args.config,
        'checkpoint': args.checkpoint,
        'boundary_band': args.boundary_band,
        'node_match_radius': node_match_radius,
        'aggregate': aggregate,
        'per_image': per_image_metrics,
    }
    print(json.dumps({'aggregate': aggregate}, indent=2, ensure_ascii=False))

    if args.output_json:
        with open(args.output_json, 'w') as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        print(f'Saved breakdown report to {args.output_json}')


if __name__ == "__main__":
    main()
