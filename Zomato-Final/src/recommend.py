"""Item-based collaborative filtering using only the ratings passed to fit."""

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity


class RestaurantRatings:
    def fit(self, ratings):
        matrix = ratings.pivot(
            index="user_id", columns="restaurant_id", values="rating"
        ).sort_index(axis=1)
        self.overall = ratings.rating.mean()
        self.means = matrix.mean(axis=1).to_dict()
        self.items = matrix.columns.to_numpy()
        self.position = {item: i for i, item in enumerate(self.items)}
        centered = matrix.sub(matrix.mean(axis=1), axis=0)
        self.similarity = cosine_similarity(centered.fillna(0).to_numpy().T)
        # A rating at the user's mean is still a known rating.
        self.known = {uid: row.dropna().to_dict() for uid, row in centered.iterrows()}
        return self

    def predict(self, user, item):
        if user not in self.means:
            return self.overall
        base = self.means[user]
        if item not in self.position:
            return base
        scores = self.similarity[self.position[item]]
        rated = self.known[user]
        positive = [
            (scores[self.position[j]], j)
            for j in rated
            if scores[self.position[j]] > 0 and j != item
        ]
        nearest = sorted(positive, key=lambda pair: (-pair[0], pair[1]))[:10]
        if not nearest:
            return base
        return base + sum(s * rated[j] for s, j in nearest) / sum(
            abs(s) for s, j in nearest
        )

    def top_five(self, user):
        known = self.known.get(user, {})
        options = [
            (i, round(float(self.predict(user, i)), 6))
            for i in self.items
            if i not in known
        ]
        return sorted(options, key=lambda pair: (-pair[1], pair[0]))[:5]
