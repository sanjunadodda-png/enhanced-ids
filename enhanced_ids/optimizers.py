"""Small, configurable binary MVO feature selection and ALO-style tuning."""

import numpy as np
from sklearn.metrics import accuracy_score
from sklearn.tree import DecisionTreeClassifier


class MVOFeatureSelector:
    """
    Binary MVO-inspired feature selector.

    Candidate feature masks are scored with the paper's 0.9 error / 0.1
    feature-count objective. The transfer and wormhole steps are represented
    by feature inheritance from good solutions and movement toward the elite.
    """

    def __init__(
        self,
        population_size: int = 6,
        iterations: int = 4,
        alpha: float = 0.9,
        seed: int = 42,
        target_features: int | None = None,
    ) -> None:
        self.population_size = max(4, population_size)
        self.iterations = max(1, iterations)
        self.alpha = alpha
        self.rng = np.random.default_rng(seed)
        self.target_features = target_features
        self.feature_mask_: np.ndarray | None = None
        self.best_fitness_: float | None = None

    def _match_feature_count(self, mask: np.ndarray) -> np.ndarray:
        """Keep candidate masks at the requested size when one is supplied."""
        if self.target_features is None:
            if not mask.any():
                mask[self.rng.integers(len(mask))] = True
            return mask

        selected = np.flatnonzero(mask)
        target = self.target_features
        if len(selected) > target:
            remove = self.rng.choice(selected, len(selected) - target, replace=False)
            mask[remove] = False
        elif len(selected) < target:
            unselected = np.flatnonzero(~mask)
            add = self.rng.choice(unselected, target - len(selected), replace=False)
            mask[add] = True
        return mask

    def _score(
        self,
        mask: np.ndarray,
        x_train: np.ndarray,
        y_train: np.ndarray,
        x_valid: np.ndarray,
        y_valid: np.ndarray,
    ) -> float:
        if not mask.any():
            return 1.0
        classifier = DecisionTreeClassifier(
            max_depth=8,
            class_weight="balanced",
            random_state=42,
        )
        classifier.fit(x_train[:, mask], y_train)
        prediction = classifier.predict(x_valid[:, mask])
        error_rate = 1.0 - accuracy_score(y_valid, prediction)
        feature_ratio = float(mask.sum()) / len(mask)
        return self.alpha * error_rate + (1.0 - self.alpha) * feature_ratio

    def fit(
        self,
        x_train: np.ndarray,
        y_train: np.ndarray,
        x_valid: np.ndarray,
        y_valid: np.ndarray,
    ) -> "MVOFeatureSelector":
        feature_count = x_train.shape[1]
        if feature_count == 0:
            raise ValueError("MVO cannot select from an empty feature table.")
        if self.target_features is not None and not 1 <= self.target_features <= feature_count:
            raise ValueError(
                f"mvo target feature count must be between 1 and {feature_count}."
            )

        population = self.rng.random(
            (self.population_size, feature_count)
        ) < 0.5
        for world in population:
            if self.target_features is not None:
                world[:] = False
                world[self.rng.choice(feature_count, self.target_features, replace=False)] = True
            else:
                self._match_feature_count(world)

        scores = np.array(
            [
                self._score(mask, x_train, y_train, x_valid, y_valid)
                for mask in population
            ],
            dtype=float,
        )
        best_index = int(np.argmin(scores))
        best_mask = population[best_index].copy()
        best_score = float(scores[best_index])

        for iteration in range(self.iterations):
            best_current = int(np.argmin(scores))
            worst_score = float(np.max(scores))
            best_current_score = float(scores[best_current])
            quality = (worst_score - scores + 1e-9) / (
                worst_score - best_current_score + 1e-9
            )
            donor_weights = quality / quality.sum()
            wep = 0.2 + 0.8 * ((iteration + 1) / self.iterations)
            tdr = 1.0 - 0.8 * ((iteration + 1) / self.iterations)

            next_population = population.copy()
            next_scores = scores.copy()
            for world_index in range(self.population_size):
                if world_index == best_current:
                    continue
                donor_index = int(
                    self.rng.choice(self.population_size, p=donor_weights)
                )
                candidate = population[world_index].copy()

                # MVO-style white-hole transfer: inherit some dimensions from
                # a better sampled solution.
                transfer_probability = min(0.75, 0.5 * quality[world_index])
                transfer = self.rng.random(feature_count) < transfer_probability
                candidate[transfer] = population[donor_index, transfer]

                # Wormhole movement: move a few dimensions toward the best
                # current solution, with a decreasing travel distance.
                wormhole = self.rng.random(feature_count) < (wep * tdr * 0.25)
                candidate[wormhole] = population[best_current, wormhole]

                # A small bit-flip keeps the search from freezing early.
                mutation_probability = 0.01 + 0.05 * (1.0 - tdr)
                mutation = self.rng.random(feature_count) < mutation_probability
                candidate[mutation] = ~candidate[mutation]
                candidate = self._match_feature_count(candidate)

                candidate_score = self._score(
                    candidate, x_train, y_train, x_valid, y_valid
                )
                if candidate_score <= scores[world_index]:
                    next_population[world_index] = candidate
                    next_scores[world_index] = candidate_score

            population, scores = next_population, next_scores
            current_best = int(np.argmin(scores))
            if scores[current_best] < best_score:
                best_mask = population[current_best].copy()
                best_score = float(scores[current_best])

        self.feature_mask_ = best_mask
        self.best_fitness_ = best_score
        return self

    def get_support(self) -> np.ndarray:
        if self.feature_mask_ is None:
            raise RuntimeError("Call fit() before requesting selected features.")
        return self.feature_mask_.copy()


class AntLionOptimizer:
    """
    Compact ALO-style continuous search for the neural-network settings.

    The objective must return a number where lower is better. This bounded
    implementation keeps the search affordable for a student laptop.
    """

    def __init__(
        self,
        population_size: int = 3,
        iterations: int = 2,
        seed: int = 42,
    ) -> None:
        self.population_size = max(2, population_size)
        self.iterations = max(1, iterations)
        self.rng = np.random.default_rng(seed)

    def search(self, objective) -> tuple[np.ndarray, float]:
        ants = self.rng.random((self.population_size, 4))
        antlions = ants.copy()
        scores = np.array([objective(vector) for vector in antlions], dtype=float)
        elite_index = int(np.argmin(scores))
        elite = antlions[elite_index].copy()
        elite_score = float(scores[elite_index])

        for iteration in range(self.iterations):
            quality = 1.0 / (scores + 1e-6)
            weights = quality / quality.sum()
            radius = max(
                0.05,
                1.0 - ((iteration + 1) / self.iterations),
            )
            next_antlions = antlions.copy()
            next_scores = scores.copy()

            for ant_index in range(self.population_size):
                selected_index = int(
                    self.rng.choice(self.population_size, p=weights)
                )
                selected_antlion = antlions[selected_index]
                random_walk = self.rng.uniform(-radius, radius, size=4)
                candidate = np.clip(
                    0.5 * (selected_antlion + elite) + 0.25 * random_walk,
                    0.0,
                    1.0,
                )
                candidate_score = float(objective(candidate))

                if candidate_score < next_scores[selected_index]:
                    next_antlions[selected_index] = candidate
                    next_scores[selected_index] = candidate_score
                if candidate_score < elite_score:
                    elite = candidate.copy()
                    elite_score = candidate_score

            antlions, scores = next_antlions, next_scores

        return elite, elite_score
