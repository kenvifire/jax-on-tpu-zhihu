"""JAX on TPU 实战（一）：jit、grad、vmap 示例代码。

Runs on CPU, GPU or TPU without changes.
"""
import jax
import jax.numpy as jnp


def loss(w, x, y):
    pred = x @ w
    return jnp.mean((pred - y) ** 2)


def main():
    print("devices:", jax.devices())

    # 1. grad + jit: fit a linear model with gradient descent
    grad_fn = jax.jit(jax.grad(loss))  # 先求梯度，再编译

    key = jax.random.PRNGKey(0)
    kx, _ = jax.random.split(key)
    x = jax.random.normal(kx, (128, 4))
    true_w = jnp.array([1.0, -2.0, 3.0, 0.5])
    y = x @ true_w
    w = jnp.zeros(4)

    for _ in range(200):
        w = w - 0.1 * grad_fn(w, x, y)
    print("fitted w:", w)  # [ 1.  -2.   3.   0.5] 左右

    # 2. vmap: per-example gradients, no loop and no change to loss
    per_example_grad = jax.vmap(jax.grad(loss), in_axes=(None, 0, 0))
    g = per_example_grad(w, x[:, None, :], y[:, None])
    print("per-example grad shape:", g.shape)  # (128, 4)

    # 3. What JAX recorded while tracing
    print(jax.make_jaxpr(loss)(w, x, y))

    # 4. jit traces on the first call and whenever the shape changes
    @jax.jit
    def f(v):
        print("tracing, v =", v)
        return v * 2

    f(jnp.ones(3))  # prints: tracing
    f(jnp.ones(3))  # no print, reuses the compiled code
    f(jnp.ones(5))  # new shape, traces and compiles again


if __name__ == "__main__":
    main()
