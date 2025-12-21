import jax
import jax.numpy as jnp
from flax import nnx
import optax
import numpy as np
import os
import pickle
import urllib.request
import tarfile
import torch
from torch.utils.data import Dataset, DataLoader

class CIFAR10Dataset(Dataset):
    def __init__(self, data_dir: str = "./data", train: bool = True):
        self.data_dir = data_dir
        self.train = train
        self.images = []
        self.labels = []

        self._download_if_needed()
        self._load_data()

    def _download_if_needed(self):
        """下载 CIFAR-10 数据集"""
        url = "https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz"
        tar_path = os.path.join(self.data_dir, "cifar-10-python.tar.gz")
        extract_path = os.path.join(self.data_dir, "cifar-10-batches-py")

        if not os.path.exists(extract_path):
            print("Downloading CIFAR-10 dataset...")
            os.makedirs(self.data_dir, exist_ok=True)
            urllib.request.urlretrieve(url, tar_path)

            with tarfile.open(tar_path, 'r:gz') as tar:
                tar.extractall(self.data_dir)
            os.remove(tar_path)
            print("Download completed!")

    def _unpickle(self, file_path: str) -> dict:
        """解析 CIFAR-10 的 pickle 文件"""
        with open(file_path, 'rb') as f:
            return pickle.load(f, encoding='bytes')

    def _load_data(self):
        """加载 CIFAR-10 数据（HWC 格式）"""
        data_files = [f"data_batch_{i}" for i in range(1, 6)] if self.train else ["test_batch"]
        base_path = os.path.join(self.data_dir, "cifar-10-batches-py")

        all_images = []
        all_labels = []
        for file_name in data_files:
            file_path = os.path.join(base_path, file_name)
            batch = self._unpickle(file_path)
            images = batch[b'data'].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
            labels = batch[b'labels']

            all_images.append(images)
            all_labels.extend(labels)

        self.images = np.concatenate(all_images, axis=0).astype(np.float32)
        self.labels = np.array(all_labels, dtype=np.int32)
        print(f"Loaded {len(self.images)} {'train' if self.train else 'test'} samples")

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        """返回：(图像, 标签)，图像已归一化到[-1, 1]"""
        image = self.images[idx] / 255.0  
        image = (image - 0.5) / 0.5       
        label = self.labels[idx]
        return image, label

def get_dataloaders(batch_size: int = 128):
    train_dataset = CIFAR10Dataset(train=True)
    test_dataset = CIFAR10Dataset(train=False)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=2,
        pin_memory=True
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=2,
        pin_memory=True
    )
    return train_loader, test_loader

class ImprovedCNN(nnx.Module):
    def __init__(self, rngs: nnx.Rngs):
        self.conv1 = nnx.Conv(
            in_features=3,
            out_features=64,
            kernel_size=(5, 5),
            padding='SAME',
            rngs=rngs,
        )
        self.conv2 = nnx.Conv(
            in_features=64,
            out_features=128,
            kernel_size=(3, 3),
            padding='SAME',
            rngs=rngs,
        )
        self.conv3 = nnx.Conv(
            in_features=128,
            out_features=256,
            kernel_size=(3, 3),
            padding='SAME',
            rngs=rngs,
        )
        self.dense1 = nnx.Linear(
            in_features=4096,  
            out_features=256,
            rngs=rngs,
        )
        self.dense2 = nnx.Linear(
            in_features=256,
            out_features=10,
            rngs=rngs,
        )

    def __call__(self, x):
        x = self.conv1(x)
        x = nnx.relu(x)
        x = nnx.max_pool(x, window_shape=(2, 2), strides=(2, 2))  

        x = self.conv2(x)
        x = nnx.relu(x)
        x = nnx.max_pool(x, window_shape=(2, 2), strides=(2, 2))  

        x = self.conv3(x)
        x = nnx.relu(x)
        x = nnx.max_pool(x, window_shape=(2, 2), strides=(2, 2))  

        x = x.reshape((x.shape[0], -1)) 
        x = self.dense1(x)
        x = nnx.relu(x)
        x = self.dense2(x)
        return x

def cross_entropy_loss(logits, labels):
    one_hot = jax.nn.one_hot(labels, num_classes=10)
    return optax.softmax_cross_entropy(logits, one_hot).mean()


def compute_accuracy(logits, labels):
    return jnp.mean(jnp.argmax(logits, axis=-1) == labels)


def create_train_state(rng, lr=0.005):
    rngs = nnx.Rngs(rng)
    model = ImprovedCNN(rngs=rngs)
    model(jnp.ones((1, 32, 32, 3), dtype=jnp.float32))
    graphdef, params = nnx.split(model)

    warmup_steps = 75
    total_steps = 10 * (50000 // 128)  
    schedule = optax.join_schedules(
        [optax.linear_schedule(0.0, lr, warmup_steps),
         optax.cosine_decay_schedule(lr, total_steps - warmup_steps)],
        boundaries=[warmup_steps]
    )
    tx = optax.adamw(learning_rate=schedule, weight_decay=1e-4)

    opt_state = tx.init(params)
    return nnx.TrainState(
        graphdef=graphdef,
        params=params,
        tx=tx,
        opt_state=opt_state,
        step=0
    )
@jax.jit
def train_step(state, batch):
    images, labels = batch

    def loss_fn(params):
        model = nnx.merge(state.graphdef, params)
        logits = model(images)
        loss = cross_entropy_loss(logits, labels)
        return loss, logits

    (loss, logits), grads = jax.value_and_grad(loss_fn, has_aux=True)(state.params)
    state = state.apply_gradients(grads=grads)
    acc = compute_accuracy(logits, labels)
    return state, loss, acc


@jax.jit
def eval_step(state, batch):
    images, labels = batch
    model = nnx.merge(state.graphdef, state.params)  
    logits = model(images)
    loss = cross_entropy_loss(logits, labels)
    acc = compute_accuracy(logits, labels)
    return loss, acc

def main():
    rng = jax.random.PRNGKey(42)
    state = create_train_state(rng)
    train_loader, test_loader = get_dataloaders(batch_size=128)

    for epoch in range(10):
        train_loss, train_acc = [], []
        for batch in train_loader:
            images = jnp.array(batch[0].numpy())
            labels = jnp.array(batch[1].numpy())
            state, l, a = train_step(state, (images, labels))
            train_loss.append(np.array(l))
            train_acc.append(np.array(a))

        print(f"Epoch {epoch+1}: Loss={np.mean(train_loss):.4f}, Train Acc={np.mean(train_acc):.4f}")

        test_loss, test_acc = [], []
        for batch in test_loader:
            images = jnp.array(batch[0].numpy())
            labels = jnp.array(batch[1].numpy())
            l, a = eval_step(state, (images, labels))
            test_loss.append(np.array(l))
            test_acc.append(np.array(a))

        print(f"Test Acc={np.mean(test_acc):.4f}\n")

    print("Training completed!")


if __name__ == "__main__":
    main()



            
