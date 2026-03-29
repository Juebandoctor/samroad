import numpy as np
import torch
from torch.utils.data import Dataset
import cv2
import math
import graph_utils
import rtree
import scipy
import pickle
import os
import addict
import json



def read_rgb_img(path):
    bgr = cv2.imread(path)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return rgb

def cityscale_data_partition():
    # dataset partition
    indrange_train = []
    indrange_test = []
    indrange_validation = []

    for x in range(180):
        if x % 10 < 8 :
            indrange_train.append(x)

        if x % 10 == 9:
            indrange_test.append(x)

        if x % 20 == 18:
            indrange_validation.append(x)

        if x % 20 == 8:
            indrange_test.append(x)
    return indrange_train, indrange_validation, indrange_test


def spacenet_data_partition():
    # dataset partition
    with open('./spacenet/data_split.json','r') as jf:
        data_list = json.load(jf)
        # data_list = data_list['test'] + data_list['validation'] + data_list['train']
    # train_list = [tile_index for _, tile_index in data_list['train']]
    # val_list = [tile_index for _, tile_index in data_list['validation']]
    # test_list = [tile_index for _, tile_index in data_list['test']]
    train_list = data_list['train']
    val_list = data_list['validation']
    test_list = data_list['test']
    return train_list, val_list, test_list


def get_patch_info_one_img(image_index, image_size, sample_margin, patch_size, patches_per_edge):
    patch_info = []
    sample_min = sample_margin
    sample_max = image_size - (patch_size + sample_margin)
    eval_samples = np.linspace(start=sample_min, stop=sample_max, num=patches_per_edge)
    eval_samples = [round(x) for x in eval_samples]
    for x in eval_samples:
        for y in eval_samples:
            patch_info.append(
                (image_index, (x, y), (x + patch_size, y + patch_size))
            )
    return patch_info


class GraphLabelGenerator():
    def __init__(self, config, full_graph, coord_transform):
        self.config = config
        # full_graph: sat2graph format
        # coord_transform: lambda, [N, 2] array -> [N, 2] array
        # convert to igraph for high performance
        self.full_graph_origin = graph_utils.igraph_from_adj_dict(full_graph, coord_transform)
        # find crossover points, we'll avoid predicting these as keypoints
        self.crossover_points = graph_utils.find_crossover_points(self.full_graph_origin)
        # subdivide version
        # TODO: check proper resolution
        self.subdivide_resolution = 4
        self.full_graph_subdivide = graph_utils.subdivide_graph(self.full_graph_origin, self.subdivide_resolution)
        # np array, maybe faster
        self.subdivide_points = np.array(self.full_graph_subdivide.vs['point'])
        # pre-build spatial index
        # rtree for box queries
        self.graph_rtee = rtree.index.Index()
        for i, v in enumerate(self.subdivide_points):
            x, y = v
            # hack to insert single points
            self.graph_rtee.insert(i, (x, y, x, y))
        # kdtree for spherical query
        self.graph_kdtree = scipy.spatial.KDTree(self.subdivide_points)

        # pre-exclude points near crossover points
        crossover_exclude_radius = 4
        exclude_indices = set()
        for p in self.crossover_points:
            nearby_indices = self.graph_kdtree.query_ball_point(p, crossover_exclude_radius)
            exclude_indices.update(nearby_indices)
        self.exclude_indices = exclude_indices

        # Find intersection points, these will always be kept in nms
        itsc_indices = set()
        point_num = len(self.full_graph_subdivide.vs)
        for i in range(point_num):
            if self.full_graph_subdivide.degree(i) != 2:
                itsc_indices.add(i)
        self.nms_score_override = np.zeros((point_num, ), dtype=np.float32)
        self.nms_score_override[np.array(list(itsc_indices))] = 2.0  # itsc points will always be kept

        # Points near crossover and intersections are interesting.
        # they will be more frequently sampled
        interesting_indices = set()
        interesting_radius = 32
        # near itsc
        for i in itsc_indices:
            p = self.subdivide_points[i]
            nearby_indices = self.graph_kdtree.query_ball_point(p, interesting_radius)
            interesting_indices.update(nearby_indices)
        for p in self.crossover_points:
            nearby_indices = self.graph_kdtree.query_ball_point(np.array(p), interesting_radius)
            interesting_indices.update(nearby_indices)
        self.sample_weights = np.full((point_num, ), 0.1, dtype=np.float32)
        self.sample_weights[list(interesting_indices)] = 0.9

    def _get_config(self, key, default):
        return getattr(self.config, key, default)

    def _fake_patch_samples(self):
        sample_num = self.config.TOPO_SAMPLE_NUM
        max_nbr_queries = self.config.MAX_NEIGHBOR_QUERIES
        fake_points = np.array([[0.0, 0.0]], dtype=np.float32)
        fake_sample = ([[0, 0]] * max_nbr_queries, [False] * max_nbr_queries, [False] * max_nbr_queries)
        return fake_points, [fake_sample] * sample_num

    def _transform_points_to_patch_frame(self, points, x0, y0, rot_index):
        if points.shape[0] == 0:
            return np.zeros((0, 2), dtype=np.float32)

        points = np.array(points, dtype=np.float32, copy=True)
        points -= np.array([x0, y0], dtype=np.float32)[np.newaxis, :]
        points = np.concatenate([points, np.ones((points.shape[0], 1), dtype=np.float32)], axis=1)
        trans = np.array([
            [1, 0, -0.5 * self.config.PATCH_SIZE],
            [0, 1, -0.5 * self.config.PATCH_SIZE],
            [0, 0, 1],
        ], dtype=np.float32)
        # ccw 90 deg in img (x, y)
        rot = np.array([
            [0, 1, 0],
            [-1, 0, 0],
            [0, 0, 1],
        ], dtype=np.float32)
        points = points @ trans.T @ np.linalg.matrix_power(rot.T, rot_index) @ np.linalg.inv(trans.T)
        return points[:, :2]

    def _sample_false_positive_points(self, existing_points, fp_num, min_dist):
        if fp_num <= 0:
            return np.zeros((0, 2), dtype=np.float32)

        patch_size = float(self.config.PATCH_SIZE)
        sampled = []
        max_trials = max(32, fp_num * 40)
        all_existing = np.array(existing_points, dtype=np.float32, copy=True)
        for _ in range(max_trials):
            if len(sampled) >= fp_num:
                break
            candidate = np.random.uniform(0.0, patch_size, size=(2, )).astype(np.float32)
            is_far = True
            if all_existing.shape[0] > 0:
                distances = np.linalg.norm(all_existing - candidate[np.newaxis, :], axis=1)
                is_far = np.all(distances >= min_dist)
            if is_far and len(sampled) > 0:
                sampled_np = np.array(sampled, dtype=np.float32)
                distances = np.linalg.norm(sampled_np - candidate[np.newaxis, :], axis=1)
                is_far = np.all(distances >= min_dist)
            if is_far:
                sampled.append(candidate)

        if len(sampled) == 0:
            return np.zeros((0, 2), dtype=np.float32)
        return np.array(sampled, dtype=np.float32)
    
    def sample_patch(self, patch, rot_index = 0):
        (x0, y0), (x1, y1) = patch
        query_box = (min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))
        patch_indices_all = set(self.graph_rtee.intersection(query_box))
        patch_indices = patch_indices_all - self.exclude_indices

        # Use NMS to downsample, params shall resemble inference time
        patch_indices = np.array(list(patch_indices))
        if len(patch_indices) == 0:
            # Empty patches are rare, but keep the original null-path behaviour.
            return self._fake_patch_samples()

        patch_points = self.subdivide_points[patch_indices, :]
        
        # random scores to emulate different random configurations that all share a
        # similar spacing between sampled points
        # raise scores for intersction points so they are always kept
        nms_scores = np.random.uniform(low=0.9, high=1.0, size=patch_indices.shape[0])
        nms_score_override = self.nms_score_override[patch_indices]
        nms_scores = np.maximum(nms_scores, nms_score_override)
        nms_radius = self.config.ROAD_NMS_RADIUS
        
        # kept_indces are into the patch_points array
        nmsed_points, kept_indices = graph_utils.nms_points(patch_points, nms_scores, radius=nms_radius, return_indices=True)
        # now this is into the subdivide graph
        nmsed_indices = patch_indices[kept_indices]
        if nmsed_points.shape[0] == 0:
            return self._fake_patch_samples()

        # Transform GT-backed candidate points into the patch frame before augmentation.
        gt_points_patch = self._transform_points_to_patch_frame(nmsed_points, x0, y0, rot_index)
        gt_indices_patch = np.array(nmsed_indices, dtype=np.int32)

        enable_point_drop = self._get_config('ENABLE_POINT_DROP', False)
        if enable_point_drop:
            drop_prob = float(self._get_config('POINT_DROP_PROB', 0.0))
            keep_mask = np.random.uniform(size=gt_points_patch.shape[0]) >= drop_prob
        else:
            keep_mask = np.ones((gt_points_patch.shape[0], ), dtype=bool)

        gt_points_patch = gt_points_patch[keep_mask]
        gt_indices_patch = gt_indices_patch[keep_mask]
        gt_sample_weights = self.sample_weights[gt_indices_patch] if gt_indices_patch.shape[0] > 0 else np.zeros((0, ), dtype=np.float32)

        enable_point_jitter = self._get_config('ENABLE_POINT_JITTER', True)
        if enable_point_jitter and gt_points_patch.shape[0] > 0:
            jitter_std = float(self._get_config('POINT_JITTER_STD', 1.0))
            gt_points_patch = gt_points_patch + np.random.normal(0.0, jitter_std, size=gt_points_patch.shape).astype(np.float32)

        if gt_points_patch.shape[0] > 0:
            gt_points_patch = np.clip(gt_points_patch, 0.0, float(self.config.PATCH_SIZE) - 1e-3)

        enable_point_fp = self._get_config('ENABLE_POINT_FP', False)
        fp_num = int(self._get_config('POINT_FP_NUM', 0)) if enable_point_fp else 0
        fp_min_dist = float(self._get_config('POINT_FP_MIN_DIST', float(self.config.ROAD_NMS_RADIUS)))
        fp_points_patch = self._sample_false_positive_points(gt_points_patch, fp_num, fp_min_dist)

        augmented_points = gt_points_patch
        point_is_gt = np.ones((gt_points_patch.shape[0], ), dtype=bool)
        point_gt_indices = gt_indices_patch
        point_sample_weights = gt_sample_weights.astype(np.float32)
        if fp_points_patch.shape[0] > 0:
            augmented_points = np.concatenate([augmented_points, fp_points_patch], axis=0) if augmented_points.shape[0] > 0 else fp_points_patch
            point_is_gt = np.concatenate([point_is_gt, np.zeros((fp_points_patch.shape[0], ), dtype=bool)], axis=0)
            point_gt_indices = np.concatenate([point_gt_indices, -np.ones((fp_points_patch.shape[0], ), dtype=np.int32)], axis=0)
            fp_sample_weight = float(np.min(gt_sample_weights)) if gt_sample_weights.shape[0] > 0 else 1.0
            point_sample_weights = np.concatenate(
                [point_sample_weights, np.full((fp_points_patch.shape[0], ), fp_sample_weight, dtype=np.float32)],
                axis=0
            )

        augmented_point_num = augmented_points.shape[0]
        if augmented_point_num == 0:
            return self._fake_patch_samples()

        sample_num = self.config.TOPO_SAMPLE_NUM  # has to be greater than 1
        sample_weights = point_sample_weights
        if np.sum(sample_weights) <= 0:
            sample_weights = np.ones((augmented_point_num, ), dtype=np.float32)
        sample_indices_in_points = np.random.choice(
            np.arange(start=0, stop=augmented_point_num, dtype=np.int32),
            size=sample_num,
            replace=True,
            p=sample_weights / np.sum(sample_weights),
        )

        radius = self.config.NEIGHBOR_RADIUS
        max_nbr_queries = self.config.MAX_NEIGHBOR_QUERIES  # has to be greater than 1
        point_kdtree = scipy.spatial.KDTree(augmented_points)
        sampled_points = augmented_points[sample_indices_in_points, :]
        # [n_sample, n_nbr]
        # k+1 because the nearest one is always self
        knn_d, knn_idx = point_kdtree.query(sampled_points, k=max_nbr_queries + 1, distance_upper_bound=radius)
        knn_idx = np.atleast_2d(knn_idx)


        samples = []

        for i in range(sample_num):
            source_point_idx = int(sample_indices_in_points[i])
            valid_nbr_indices = knn_idx[i, knn_idx[i, :] < augmented_point_num]
            valid_nbr_indices = valid_nbr_indices[valid_nbr_indices != source_point_idx]

            source_is_gt = bool(point_is_gt[source_point_idx])
            source_node = int(point_gt_indices[source_point_idx]) if source_is_gt else -1
            gt_target_nodes = []
            gt_target_lookup = {}
            for target_point_idx in valid_nbr_indices:
                target_point_idx = int(target_point_idx)
                if point_is_gt[target_point_idx]:
                    gt_target_node = int(point_gt_indices[target_point_idx])
                    gt_target_nodes.append(gt_target_node)
                    gt_target_lookup[target_point_idx] = gt_target_node

            if source_is_gt and len(gt_target_nodes) > 0:
                reached_nodes = graph_utils.bfs_with_conditions(
                    self.full_graph_subdivide,
                    source_node,
                    set(gt_target_nodes),
                    radius // self.subdivide_resolution,
                )
            else:
                reached_nodes = set()

            shall_connect = []
            pairs = []
            valid = []
            for target_point_idx in valid_nbr_indices:
                target_point_idx = int(target_point_idx)
                pairs.append((source_point_idx, target_point_idx))
                valid.append(True)
                target_is_gt = bool(point_is_gt[target_point_idx])
                connected = source_is_gt and target_is_gt and (gt_target_lookup[target_point_idx] in reached_nodes)
                shall_connect.append(connected)

            # zero-pad
            for i in range(len(pairs), max_nbr_queries):
                pairs.append((source_point_idx, source_point_idx))
                shall_connect.append(False)
                valid.append(False)

            samples.append((pairs, shall_connect, valid))

        return augmented_points.astype(np.float32), samples
    

def test_graph_label_generator():
    if not os.path.exists('debug'):
        os.mkdir('debug')

    dataset = 'spacenet'
    if dataset == 'cityscale':
        rgb_path = './cityscale/20cities/region_166_sat.png'
        # Load GT Graph
        gt_graph = pickle.load(open(f"./cityscale/20cities/region_166_refine_gt_graph.p",'rb'))
        coord_transform = lambda v : v[:, ::-1]
    elif dataset == 'spacenet':
        rgb_path = 'spacenet/RGB_1.0_meter/AOI_2_Vegas_210__rgb.png'
        # Load GT Graph
        gt_graph = pickle.load(open(f"spacenet/RGB_1.0_meter/AOI_2_Vegas_210__gt_graph.p",'rb'))
        # gt_graph = pickle.load(open(f"spacenet/RGB_1.0_meter/AOI_4_Shanghai_1061__gt_graph_dense_spacenet.p",'rb'))
        
        coord_transform = lambda v : np.stack([v[:, 1], 400 - v[:, 0]], axis=1)
        # coord_transform = lambda v : v[:, ::-1]
    rgb = read_rgb_img(rgb_path)
    config = addict.Dict()
    config.PATCH_SIZE = 256
    config.ROAD_NMS_RADIUS = 16
    config.TOPO_SAMPLE_NUM = 4
    config.NEIGHBOR_RADIUS = 64
    config.MAX_NEIGHBOR_QUERIES = 16
    gen = GraphLabelGenerator(config, gt_graph, coord_transform)
    patch = ((x0, y0), (x1, y1)) = ((64, 64), (64+config.PATCH_SIZE, 64+config.PATCH_SIZE))
    test_num = 64
    for i in range(test_num):
        rot_index = np.random.randint(0, 4)
        points, samples = gen.sample_patch(patch, rot_index=rot_index)
        rgb_patch = rgb[y0:y1, x0:x1, ::-1].copy()
        rgb_patch = np.rot90(rgb_patch, rot_index, (0, 1)).copy()
        for pairs, shall_connect, valid in samples:
            color = tuple(int(c) for c in np.random.randint(0, 256, size=3))

            for (src, tgt), connected, is_valid in zip(pairs, shall_connect, valid):
                if not is_valid:
                    continue
                p0, p1 = points[src], points[tgt]
                cv2.circle(rgb_patch, p0.astype(np.int32), 4, color, -1)
                cv2.circle(rgb_patch, p1.astype(np.int32), 2, color, -1)
                if connected:
                    cv2.line(
                        rgb_patch,
                        (int(p0[0]), int(p0[1])),
                        (int(p1[0]), int(p1[1])),
                        (255, 255, 255),
                        1,
                    )
        cv2.imwrite(f'debug/viz_{i}.png', rgb_patch)

        
def graph_collate_fn(batch):
    keys = batch[0].keys()
    collated = {}
    for key in keys:
        if key == 'graph_points':
            tensors = [item[key] for item in batch]
            max_point_num = max([x.shape[0] for x in tensors])
            padded = []
            for x in tensors:
                pad_num = max_point_num - x.shape[0]
                padded_x = torch.concat([x, torch.zeros(pad_num, 2)], dim=0)
                padded.append(padded_x)
            collated[key] = torch.stack(padded, dim=0)
        else:
            collated[key] = torch.stack([item[key] for item in batch], dim=0)
    return collated



class SatMapDataset(Dataset):
    def __init__(self, config, is_train, dev_run=False):
        self.config = config
        
        assert self.config.DATASET in {'cityscale', 'spacenet'}
        if self.config.DATASET == 'cityscale':
            self.IMAGE_SIZE = 2048
            # TODO: SAMPLE_MARGIN here is for training, the one in config is for inference
            self.SAMPLE_MARGIN = 64

            rgb_pattern = './cityscale/20cities/region_{}_sat.png'
            keypoint_mask_pattern = './cityscale/processed/keypoint_mask_{}.png'
            road_mask_pattern = './cityscale/processed/road_mask_{}.png'
            gt_graph_pattern = './cityscale/20cities/region_{}_refine_gt_graph.p'
            
            train, val, test = cityscale_data_partition()

            # coord-transform = (r, c) -> (x, y)
            # takes [N, 2] points
            coord_transform = lambda v : v[:, ::-1]

        elif self.config.DATASET == 'spacenet':
            self.IMAGE_SIZE = 400
            self.SAMPLE_MARGIN = 0

            rgb_pattern = './spacenet/RGB_1.0_meter/{}__rgb.png'
            keypoint_mask_pattern = './spacenet/processed/keypoint_mask_{}.png'
            road_mask_pattern = './spacenet/processed/road_mask_{}.png'
            gt_graph_pattern = './spacenet/RGB_1.0_meter/{}__gt_graph.p'
            
            train, val, test = spacenet_data_partition()

            # coord-transform ??? -> (x, y)
            # takes [N, 2] points
            coord_transform = lambda v : np.stack([v[:, 1], 400 - v[:, 0]], axis=1)

        self.is_train = is_train

        train_split = train + val
        test_split = test

        tile_indices = train_split if self.is_train else test_split
        self.tile_indices = tile_indices
        
        # Stores all imgs in memory.
        self.rgbs, self.keypoint_masks, self.road_masks = [], [], []
        # For graph label generation.
        self.graph_label_generators = []

        ##### FAST DEBUG
        if dev_run:
            tile_indices = tile_indices[:4]
        ##### FAST DEBUG

        for tile_idx in tile_indices:
            print(f'loading tile {tile_idx}')
            rgb_path = rgb_pattern.format(tile_idx)
            road_mask_path = road_mask_pattern.format(tile_idx)
            keypoint_mask_path = keypoint_mask_pattern.format(tile_idx)

            # graph label gen
            # gt graph: dict for adj list, for cityscale set keys are (r, c) nodes, values are list of (r, c) nodes
            # I don't know what coord system spacenet uses but we convert them all to (x, y)
            gt_graph_adj = pickle.load(open(gt_graph_pattern.format(tile_idx),'rb'))
            if len(gt_graph_adj) == 0:
                print(f'===== skipped empty tile {tile_idx} =====')
                continue

            self.rgbs.append(read_rgb_img(rgb_path))
            self.road_masks.append(cv2.imread(road_mask_path, cv2.IMREAD_GRAYSCALE))
            self.keypoint_masks.append(cv2.imread(keypoint_mask_path, cv2.IMREAD_GRAYSCALE))
            graph_label_generator = GraphLabelGenerator(config, gt_graph_adj, coord_transform)
            self.graph_label_generators.append(graph_label_generator)
            
        
        self.sample_min = self.SAMPLE_MARGIN
        self.sample_max = self.IMAGE_SIZE - (self.config.PATCH_SIZE + self.SAMPLE_MARGIN)

        if not self.is_train:
            eval_patches_per_edge = math.ceil((self.IMAGE_SIZE - 2 * self.SAMPLE_MARGIN) / self.config.PATCH_SIZE)
            self.eval_patches = []
            for i in range(len(tile_indices)):
                self.eval_patches += get_patch_info_one_img(
                    i, self.IMAGE_SIZE, self.SAMPLE_MARGIN, self.config.PATCH_SIZE, eval_patches_per_edge
                )

    def __len__(self):
        if self.is_train:
            # Pixel seen in one epoch ~ 17 x total pixels in training set
            if self.config.DATASET == 'cityscale':
                return max(1, int(self.IMAGE_SIZE / self.config.PATCH_SIZE)) ** 2 * 2500
            elif self.config.DATASET == 'spacenet':
                return 84667
        else:
            return len(self.eval_patches)

    def __getitem__(self, idx):
        # Sample a patch.
        if self.is_train:
            img_idx = np.random.randint(low=0, high=len(self.rgbs))
            begin_x = np.random.randint(low=self.sample_min, high=self.sample_max+1)
            begin_y = np.random.randint(low=self.sample_min, high=self.sample_max+1)
            end_x, end_y = begin_x + self.config.PATCH_SIZE, begin_y + self.config.PATCH_SIZE
        else:
            # Returns eval patch
            img_idx, (begin_x, begin_y), (end_x, end_y) = self.eval_patches[idx]
        
        # Crop patch imgs and masks
        rgb_patch = self.rgbs[img_idx][begin_y:end_y, begin_x:end_x, :]
        keypoint_mask_patch = self.keypoint_masks[img_idx][begin_y:end_y, begin_x:end_x]
        road_mask_patch = self.road_masks[img_idx][begin_y:end_y, begin_x:end_x]

        # Augmentation
        rot_index = 0
        if self.is_train:
            rot_index = np.random.randint(0, 4)
            # CCW
            rgb_patch = np.rot90(rgb_patch, rot_index, [0,1]).copy()
            keypoint_mask_patch = np.rot90(keypoint_mask_patch, rot_index, [0, 1]).copy()
            road_mask_patch = np.rot90(road_mask_patch, rot_index, [0, 1]).copy()
        
        # Sample graph labels from patch
        patch = ((begin_x, begin_y), (end_x, end_y))
        # points are img (x, y) inside the patch.
        graph_points, topo_samples = self.graph_label_generators[img_idx].sample_patch(patch, rot_index)
        
        pairs, connected, valid = zip(*topo_samples)
        
        # rgb: [H, W, 3] 0-255
        # masks: [H, W] 0-1
        return {
            'rgb': torch.tensor(rgb_patch, dtype=torch.float32),
            'keypoint_mask': torch.tensor(keypoint_mask_patch, dtype=torch.float32) / 255.0,
            'road_mask': torch.tensor(road_mask_patch, dtype=torch.float32) / 255.0,
            
            'graph_points': torch.tensor(graph_points, dtype=torch.float32),
            'pairs': torch.tensor(pairs, dtype=torch.int32),
            'connected': torch.tensor(connected, dtype=torch.bool),
            'valid': torch.tensor(valid, dtype=torch.bool),
        }


if __name__ == '__main__':
    test_graph_label_generator()
    # train, val, test = cityscale_data_partition()
    # print(f'cityscale train {len(train)} val {len(val)} test {len(test)}')
    # train, val, test = spacenet_data_partition()
    # print(f'spacenet train {len(train)} val {len(val)} test {len(test)}')
