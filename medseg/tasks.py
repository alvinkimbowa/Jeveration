"""The segmentation requests: per dataset, the folder under data/, the instruction the backbone reads, and its classes.

The instructions follow Jeveration's NYUv2 template (jeveration.config.DENSE_INSTRUCTIONS["seg"]) with the imaging
modality named. Class names are listed in the order of the head's output channels, so channel i is label value i.
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class Task:
    name: str
    modality: str
    classes: tuple
    flip: bool                       # horizontal flips keep the anatomy plausible

    @property
    def instruction(self):
        return (f"Segment this {self.modality}: give every pixel one of these classes: "
                + ", ".join(self.classes) + ".")


TASKS = {t.name: t for t in (
    Task("busbra", "breast ultrasound image", ("background", "breast lesion"), flip=True),
    Task("echonet", "apical four-chamber echocardiography image", ("background", "left ventricle"), flip=False),
    Task("isic2018", "dermoscopy image of the skin", ("background", "skin lesion"), flip=True),
    Task("fives", "color fundus photograph of the retina", ("background", "retinal vessel"), flip=True),
)}

NUM_CLASSES = 2
