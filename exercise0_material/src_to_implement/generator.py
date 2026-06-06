import os.path
import json
import numpy as np
import matplotlib.pyplot as plt
import skimage.transform

class ImageGenerator:
    def __init__(self, file_path, label_path, batch_size, image_size, rotation=False, mirroring=False, shuffle=False):
        self.file_path = file_path
        self.label_path = label_path
        self.batch_size = batch_size
        self.image_size = image_size
        self.rotation = rotation
        self.mirroring = mirroring
        self.shuffle = shuffle
        
        with open(self.label_path, 'r') as f:
            self.labels_dict = json.load(f)
            
        # Ensure image names are strings and sorted to be deterministic if not shuffling
        self.image_names = sorted(list(self.labels_dict.keys()), key=int)
        self.num_images = len(self.image_names)
        
        self.current_index = 0
        self.epoch_count = 0
        self.total_delivered = 0
        
        self.indices = np.arange(self.num_images)
        if self.shuffle:
            np.random.shuffle(self.indices)
            
        self.class_dict = {0: 'airplane', 1: 'automobile', 2: 'bird', 3: 'cat', 4: 'deer', 5: 'dog', 6: 'frog',
                           7: 'horse', 8: 'ship', 9: 'truck'}

    def next(self):
        images = []
        labels = []
        
        for _ in range(self.batch_size):
            idx = self.indices[self.current_index]
            img_name = self.image_names[idx]
            img = np.load(os.path.join(self.file_path, img_name + '.npy'))
            
            # Resize
            if list(img.shape[:2]) != list(self.image_size[:2]):
                img = skimage.transform.resize(img, self.image_size)
            
            # Augment
            img = self.augment(img)
            
            images.append(img)
            labels.append(self.labels_dict[img_name])
            
            self.total_delivered += 1
            self.current_index += 1
            if self.current_index >= self.num_images:
                self.current_index = 0
                if self.shuffle:
                    np.random.shuffle(self.indices)
        
        return np.array(images), np.array(labels)

    def augment(self, img):
        if self.mirroring:
            if np.random.choice([True, False]):
                img = np.flip(img, axis=0) # vertical
            if np.random.choice([True, False]):
                img = np.flip(img, axis=1) # horizontal
        
        if self.rotation:
            # 0, 90, 180, 270 degrees
            k = np.random.choice([0, 1, 2, 3])
            img = np.rot90(img, k)
                
        return img

    def current_epoch(self):
        # The test expects epoch to be 0 for the first batches and 1 after the wrap-around
        # If num_images=100, batch_size=50:
        # After 1st call: total_delivered=50, epoch=0
        # After 2nd call: total_delivered=100, epoch=0
        # After 3rd call: total_delivered=150, epoch=1
        return (self.total_delivered - 1) // self.num_images if self.total_delivered > 0 else 0

    def class_name(self, x):
        return self.class_dict[x]

    def show(self):
        images, labels = self.next()
        num_images = len(images)
        rows = int(np.ceil(np.sqrt(num_images)))
        cols = int(np.ceil(num_images / rows))
        fig, axes = plt.subplots(rows, cols, figsize=(10, 10))
        for i, ax in enumerate(axes.flat):
            if i < num_images:
                ax.imshow(images[i])
                ax.set_title(self.class_name(labels[i]))
            ax.axis('off')
        plt.tight_layout()
        plt.show()
