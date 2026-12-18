# -*- coding: utf-8 -*-
"""Container class for neurons detected in a single body-part image.

Originated in ``amin-nejat/stat-atlas`` (https://github.com/amin-nejat/stat-atlas,
Varol et al. 2020, MICCAI), extracted via ``focolab/NWBelegans``
(https://github.com/focolab/NWBelegans). Neither upstream repository specifies
an explicit license file; copyright remains with the original authors.

Created on Thu Apr 23 19:10:51 2020

@author: Amin
"""

import numpy as np


class Image:
    """A list of neurons in a certain body part

    Properties:
        scale: image scale (x,y,z)
        neurons (Neuron): Array of neurons in the image (see Neurons.Neuron)

    """

    def __init__(self, bodypart, neurons=[], scale=np.ones((3))):
        """Construct an instance of this class.

        Args:
            bodypart: A string that represents which body part the
                current instance of this class corresponds to, examples are
                'head' and 'tail'
            scale: image scale (x,y,z)

        """

        # Initialize the data.
        self.bodypart = bodypart  # a string consisting the name of the worm's body part

        # Set the scale.
        self.scale = scale

        # Set the neurons
        self.neurons = neurons

    def get_positions(self, scale=1):
        """Getter of neuron positions"""
        return np.array([neuron.position * scale for neuron in self.neurons])

    def get_colors(self):
        """Getter of neuron positions

        NOTE: THIS FUNCTION MAY RETURN NANS!!!
        """

        return np.array([neuron.color for neuron in self.neurons])

    def get_colors_readout(self):
        """Getter of neuron color readouts"""
        return np.array([neuron.color_readout for neuron in self.neurons])

    def get_covariances(self):
        """Getter of neuron covariances

        NOTE: THIS FUNCTION MAY RETURN NANS!!!
        """
        return np.array([neuron.covariance for neuron in self.neurons])

    def get_aligned(self):
        """Getter for aligned neurons"""
        return np.array([neuron.aligned for neuron in self.neurons])

    def get_annotations(self):
        """Getter of neuron annotations

        NOTE: THIS FUNCTION MAY RETURN < NUM(NEURONS)!!!
        """

        return [neuron.annotation for neuron in self.neurons]

    def get_annotation_confidences(self):
        """Getter of neuron annotation_confidences"""

        return np.array([neuron.annotation_confidence for neuron in self.neurons])
