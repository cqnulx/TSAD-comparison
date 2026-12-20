"""One-class support vector machine with an RBF kernel."""

from sklearn.svm import OneClassSVM

from ...base import Base


class Detector(Base):
    def _fit(self, x):
        self.svm = OneClassSVM(kernel="rbf", gamma="scale", nu=0.5).fit(x)

    def _score(self, x):
        return -self.svm.decision_function(x)
