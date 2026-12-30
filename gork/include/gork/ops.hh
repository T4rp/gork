#ifndef GORK_OPS_H_
#define GORK_OPS_H_

#include "Tensor.hh"
#include <cassert>
#include <cstddef>
#include <stdexcept>
#include <vector>

namespace gork {

enum class TensorOp {
    NoOp,
    Input,
    Output,
    Constant,
    Matmul,
    Transpose,
    Add,
    Sub,
    Mul,
    ElementwiseSquare,
    Relu,
    ReluDeriv,
    Negate,
    HBroadcast,
    HReduce,
    VBroadcast,
    VReduce,
    GetDim,
};

const char *toString(TensorOp);

namespace ops {

template <typename T>
void matmulRaw(T *__restrict__ result, const T *__restrict__ a, const T *__restrict__ b,
               size_t a_cols, size_t a_rows, size_t b_cols, size_t b_rows) {
    for (size_t i = 0; i < a_cols; i++) {
        for (size_t j = 0; j < b_rows; j++) {
            T sum = 0;
            for (size_t k = 0; k < a_rows; k++) {
                sum += a[i + k * a_cols] * b[k + j * b_cols];
            }
            result[i + j * a_cols] = sum;
        }
    }
}

// TODO: support multiple dimensions
template <typename T>
Tensor<T> matmul(const Tensor<T> &a, const Tensor<T> &b) {
    size_t m = a.shape_[0];
    size_t n = a.shape_[1];
    size_t p = b.shape_[1];

    assert(n == b.shape_[0]);

    std::vector<size_t> size{m, p};
    Tensor<T> out{size};

    for (size_t i = 0; i < m; i++) {
        for (size_t j = 0; j < p; j++) {
            T sum = 0;
            for (size_t k = 0; k < n; k++) {
                sum += a.at({i, k}) * b.at({k, j});
            }
            out.at({i, j}) = sum;
        }
    }

    return out;
}

template <typename T>
Tensor<T> transpose(const Tensor<T> &mat) {
    assert(mat.shape_.size() == 2);

    size_t m = mat.shape_[0];
    size_t n = mat.shape_[1];

    std::vector<size_t> size{n, m};
    Tensor<T> outTensor{size};

    for (size_t i = 0; i < n; i++) {
        for (size_t j = 0; j < m; j++) {
            outTensor.at({i, j}) = mat.at({j, i});
        }
    }

    return outTensor;
}

template <typename T>
Tensor<T> add(const Tensor<T> &lhs, const Tensor<T> &rhs) {
    if (lhs.isScalar() && rhs.isScalar()) {
        Tensor<T> tensor{std::vector<size_t>{}};
        tensor.data_[0] = lhs.data_[0] + rhs.data_[0];
        return tensor;
    } else if (rhs.isScalar()) {
        Tensor<T> tensor{lhs.shape_};
        T scalar = rhs.data_[0];
        for (size_t i = 0; i < lhs.size_; i++) {
            tensor.data_[i] = lhs.data_[i] + scalar;
        }
        return tensor;
    } else if (lhs.isScalar()) {
        Tensor<T> tensor{rhs.shape_};
        T scalar = lhs.data_[0];
        for (size_t i = 0; i < rhs.size_; i++) {
            tensor.data_[i] = scalar + rhs.data_[i];
        }
        return tensor;
    } else {
        if (lhs.shape_.size() != rhs.shape_.size())
            throw std::runtime_error("Incompatible tensor shape");

        for (size_t i = 0; i < lhs.shape_.size(); i++) {
            if (lhs.shape_[i] != rhs.shape_[i])
                throw std::runtime_error("Incompatible tensor shape");
        }

        Tensor<T> tensor{lhs.shape_};
        for (size_t i = 0; i < lhs.size_; i++) {
            tensor.data_[i] = lhs.data_[i] + rhs.data_[i];
        }
        return tensor;
    };
}

template <typename T>
Tensor<T> sub(const Tensor<T> &lhs, const Tensor<T> &rhs) {
    if (lhs.isScalar() && rhs.isScalar()) {
        Tensor<T> tensor{std::vector<size_t>{}};
        tensor.data_[0] = lhs.data_[0] - rhs.data_[0];
        return tensor;
    } else if (rhs.isScalar()) {
        Tensor<T> tensor{lhs.shape_};
        T scalar = rhs.data_[0];
        for (size_t i = 0; i < lhs.size_; i++) {
            tensor.data_[i] = lhs.data_[i] - scalar;
        }
        return tensor;
    } else if (lhs.isScalar()) {
        Tensor<T> tensor{rhs.shape_};
        T scalar = lhs.data_[0];
        for (size_t i = 0; i < rhs.size_; i++) {
            tensor.data_[i] = scalar - rhs.data_[i];
        }
        return tensor;
    } else {
        if (lhs.shape_.size() != rhs.shape_.size())
            throw std::runtime_error("Incompatible tensor shape");

        for (size_t i = 0; i < lhs.shape_.size(); i++) {
            if (lhs.shape_[i] != rhs.shape_[i])
                throw std::runtime_error("Incompatible tensor shape");
        }

        Tensor<T> tensor{lhs.shape_};
        for (size_t i = 0; i < lhs.size_; i++) {
            tensor.data_[i] = lhs.data_[i] - rhs.data_[i];
        }
        return tensor;
    }
}

template <typename T>
Tensor<T> mul(const Tensor<T> &lhs, const Tensor<T> &rhs) {
    if (lhs.isScalar() && rhs.isScalar()) {
        Tensor<T> tensor{std::vector<size_t>{}};
        tensor.data_[0] = lhs.data_[0] * rhs.data_[0];
        return tensor;
    } else if (rhs.isScalar()) {
        Tensor<T> tensor{lhs.shape_};
        T scalar = rhs.data_[0];
        for (size_t i = 0; i < lhs.size_; i++) {
            tensor.data_[i] = lhs.data_[i] * scalar;
        }
        return tensor;
    } else if (lhs.isScalar()) {
        Tensor<T> tensor{rhs.shape_};
        T scalar = lhs.data_[0];
        for (size_t i = 0; i < rhs.size_; i++) {
            tensor.data_[i] = scalar * rhs.data_[i];
        }
        return tensor;
    } else {
        if (lhs.shape_.size() != rhs.shape_.size())
            throw std::runtime_error("Incompatible tensor shape");

        for (size_t i = 0; i < lhs.shape_.size(); i++) {
            if (lhs.shape_[i] != rhs.shape_[i])
                throw std::runtime_error("Incompatible tensor shape");
        }

        Tensor<T> tensor{lhs.shape_};
        for (size_t i = 0; i < lhs.size_; i++) {
            tensor.data_[i] = lhs.data_[i] * rhs.data_[i];
        }
        return tensor;
    }
}

template <typename T>
Tensor<T> elementwiseSquare(const Tensor<T> &input) {
    if (input.isScalar()) {
        Tensor<T> tensor{};
        tensor.data_[0] = input.data_[0] * input.data_[0];
        return tensor;
    } else {
        Tensor<T> tensor{input.shape_};
        for (size_t i = 0; i < input.size_; i++) {
            tensor.data_[i] = input.data_[i] * input.data_[i];
        }
        return tensor;
    }
}

template <typename T>
Tensor<T> broadcastAdd(const Tensor<T> &mat, const Tensor<T> &vec) {
    Tensor<T> tensor = mat;

    size_t m = tensor.shape_[0];
    size_t n = tensor.shape_[1];

    assert(m == vec.shape_[0]);
    assert(vec.shape_[1] == 1);

    for (size_t i = 0; i < m; i++) {
        for (size_t j = 0; j < n; j++) {
            tensor.at({i, j}) += vec.at({i, 0});
        }
    }

    return tensor;
}

template <typename T>
Tensor<T> relu(const Tensor<T> &tensor) {
    Tensor<T> newTensor = tensor;

    for (size_t i = 0; i < newTensor.size_; i++) {
        T out{0.0};

        if (newTensor.data_[i] > 0) {
            out = newTensor.data_[i];
        }

        newTensor.data_[i] = out;
    }

    return newTensor;
}

template <typename T>
Tensor<T> reluDeriv(const Tensor<T> &tensor) {
    Tensor<T> newTensor = tensor;

    for (size_t i = 0; i < newTensor.size_; i++) {
        T out{0.0};

        if (newTensor.data_[i] > 0) {
            out = 1.0;
        }

        newTensor.data_[i] = out;
    }

    return newTensor;
}

template <typename T>
Tensor<T> negate(const Tensor<T> &tensor) {
    Tensor<T> newTensor = tensor;

    for (size_t i = 0; i < newTensor.size_; i++) {
        newTensor.data_[i] *= -1;
    }

    return newTensor;
}

template <typename T>
Tensor<T> hBroadcast(const Tensor<T> &tensor, size_t count) {
    if (tensor.isScalar()) {
        Tensor<T> newTensor{std::vector<size_t>{1, count}};
        T scalar = tensor.data_[0];
        for (size_t i = 0; i < count; i++) {
            newTensor.at({0, i}) = scalar;
        }
        return newTensor;
    } else {
        Tensor<T> newTensor{std::vector<size_t>{tensor.shape_[0], count}};
        for (size_t j = 0; j < newTensor.shape_[1]; j++) {
            for (size_t i = 0; i < newTensor.shape_[0]; i++) {
                newTensor.at({i, j}) = tensor.at({i, 0});
            }
        }
        return newTensor;
    }
}

template <typename T>
Tensor<T> hReduce(const Tensor<T> &tensor) {
    Tensor<T> newTensor{std::vector<size_t>{tensor.shape_[0], 1}};

    for (size_t i = 0; i < tensor.shape_[0]; i++) {
        T sum = 0;
        for (size_t j = 0; j < tensor.shape_[1]; j++) {
            sum += tensor.at({i, j});
        }
        newTensor.at({i, 0}) = sum;
    }

    return newTensor;
}

template <typename T>
Tensor<T> vBroadcast(const Tensor<T> &tensor, size_t count) {
    if (tensor.isScalar()) {
        Tensor<T> newTensor{std::vector<size_t>{count, 1}};
        T scalar = tensor.data_[0];
        for (size_t i = 0; i < count; i++) {
            newTensor.at({i, 0}) = scalar;
        }
        return newTensor;
    } else {
        Tensor<T> newTensor{std::vector<size_t>{count, tensor.shape_[1]}};

        for (size_t j = 0; j < newTensor.shape_[1]; j++) {
            T colVal = tensor.at({0, j});
            for (size_t i = 0; i < newTensor.shape_[0]; i++) {
                newTensor.at({i, j}) = colVal;
            }
        }

        return newTensor;
    }
}

template <typename T>
Tensor<T> vReduce(const Tensor<T> &tensor) {
    Tensor<T> newTensor{std::vector<size_t>{1, tensor.shape_[1]}};

    for (size_t j = 0; j < tensor.shape_[1]; j++) {
        T sum = 0;
        for (size_t i = 0; i < tensor.shape_[0]; i++) {
            sum += tensor.at({i, j});
        }
        newTensor.at({j, 0}) = sum;
    }

    return newTensor;
}

} // namespace ops

} // namespace gork

#endif
