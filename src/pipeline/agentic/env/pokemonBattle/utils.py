import re
import numpy as np

    
def parse_enum(enum_object):
    return enum_object.name


def get_cls_attr(cls):
    attributes = [attr for attr in dir(cls)
                  if not attr.startswith('__') and not callable(getattr(cls, attr))]
    return attributes


def parse_action_func(text) -> np.array:
    actions = text.split(",")
    actions = [int(x) for x in actions]
    actions = np.asarray(actions)
    return actions