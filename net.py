"""
net.py  –  HEALPix CNN for parameter estimation from scalar E or B maps
========================================================================

Revised version addressing skewed residual distributions.

Changes from original:
    1. Loss uses reduce_mean (not reduce_sum) — equal per-sample weighting
    2. Dropout(0.1) added between every ConvNeighbours stage — regularizes backbone
    3. Final Dropout increased from 0.2 to 0.3
    4. max_epochs increased from 45 to 100, patience from 20 to 30
    5. Architecture and dense head unchanged

Output head:
    y_pred[:, 0]  ->  target parameter  (tau or r or log10_r)
    y_pred[:, 1]  ->  learned uncertainty proxy  (sigma-like)
"""

import numpy as np
import healpy as hp
import os
import pickle as pl
from tqdm import tqdm
import matplotlib.pyplot as plt
import sys
import tensorflow as tf
import random as python_random
import nnhealpix.layers
from tensorflow.keras import metrics


class TauNet:
    """HEALPix CNN to estimate tau (or r) from scalar maps."""

    def __init__(self, nside=16, batch_size=32, max_epochs=100,
                 reduce_lr_on_plateau=True, nmaps=1):
        self.nside = nside
        self.batch_size = batch_size
        self.max_epochs = max_epochs
        self.reduce_lr_on_plateau = reduce_lr_on_plateau
        self.nmaps = nmaps
        self.model = self.create_model()

    @staticmethod
    def new_loss(y_true, y_pred):
        """
        Two-term loss (same structure as collaborator code, but with reduce_mean).

        Term 1:  mean( (theta_true - theta_pred)^2 )
                 → drives prediction accuracy
        Term 2:  mean( [ (theta_true - theta_pred)^2 - sigma_pred^2 ]^2 )
                 → teaches the network to predict its own error magnitude

        Using reduce_mean instead of reduce_sum ensures each sample contributes
        equally to the gradient, regardless of batch composition.  This prevents
        high-signal samples (large r) from dominating the optimization.
        """
        yt = tf.reshape(tf.cast(y_true, tf.float32), (-1,))
        squared_residual = tf.math.square(yt - y_pred[:, 0])
        squared_sigma = tf.math.square(y_pred[:, 1])

        loss = tf.math.reduce_mean(squared_residual)
        loss += tf.math.reduce_mean(tf.math.square(squared_residual - squared_sigma))
        return loss

    def create_model(self):
        shape = (hp.nside2npix(self.nside), self.nmaps)
        inputs = tf.keras.layers.Input(shape)
        # nside 16 -> 8
        x = nnhealpix.layers.ConvNeighbours(self.nside, filters=32, kernel_size=9)(inputs)
        x = tf.keras.layers.Activation('relu')(x)
        x = nnhealpix.layers.Dgrade(self.nside, self.nside // 2)(x)
        x = tf.keras.layers.Dropout(0.1)(x)
        # nside 8 -> 4
        x = nnhealpix.layers.ConvNeighbours(self.nside // 2, filters=32, kernel_size=9)(x)
        x = tf.keras.layers.Activation('relu')(x)
        x = nnhealpix.layers.Dgrade(self.nside // 2, self.nside // 4)(x)
        x = tf.keras.layers.Dropout(0.1)(x)
        # nside 4 -> 2
        x = nnhealpix.layers.ConvNeighbours(self.nside // 4, filters=32, kernel_size=9)(x)
        x = tf.keras.layers.Activation('relu')(x)
        x = nnhealpix.layers.Dgrade(self.nside // 4, self.nside // 8)(x)
        x = tf.keras.layers.Dropout(0.1)(x)
        # nside 2 -> 1
        x = nnhealpix.layers.ConvNeighbours(self.nside // 8, filters=32, kernel_size=9)(x)
        x = tf.keras.layers.Activation('relu')(x)
        x = nnhealpix.layers.Dgrade(self.nside // 8, self.nside // 16)(x)
        # dense head
        x = tf.keras.layers.Dropout(0.3)(x)
        x = tf.keras.layers.Flatten()(x)
        x = tf.keras.layers.Dense(48)(x)
        x = tf.keras.layers.Activation('relu')(x)
        out = tf.keras.layers.Dense(2)(x)

        tf.keras.backend.clear_session()
        model = tf.keras.models.Model(inputs=inputs, outputs=out)
        return model

    def compile_and_fit(self, X_train, y_train, X_valid, y_valid):
        early_stopping = tf.keras.callbacks.EarlyStopping(
            monitor='val_loss', patience=30, mode='min'
        )
        reduce_lr = tf.keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss', factor=0.1, patience=8
        )

        self.model.compile(
            loss=self.new_loss,
            optimizer=tf.optimizers.Adam(),
            metrics=[tf.metrics.MeanSquaredError()]
        )

        callbacks = [early_stopping]
        if self.reduce_lr_on_plateau:
            callbacks.append(reduce_lr)

        history = self.model.fit(
            x=X_train, y=y_train,
            batch_size=self.batch_size, epochs=self.max_epochs,
            validation_data=(X_valid, y_valid),
            callbacks=callbacks
        )
        return history

    def predict(self, X_test):
        return self.model.predict(X_test)

    def save(self, fname):
        self.model.save(fname)

    def load(self, fname):
        self.model = tf.keras.models.load_model(
            fname,
            custom_objects={
                'OrderMap': nnhealpix.layers.OrderMap,
                'new_loss': self.new_loss,
            }
        )


# RNet is the same architecture — alias for clarity
RNet = TauNet
