from torch import nn


class ReconstructionBrixColorLoss(nn.Module):
    """
    This loss combines the reconstruction loss of the auto-encoder with the classification loss
    for the color and the regression loss for the brix degree.
    The three losses are weighted by alpha and beta.
    """
    def __init__(self, alpha=1, beta=1):
        super(ReconstructionBrixColorLoss, self).__init__()
        self.alpha = alpha
        self.beta = beta
        self.mse_loss = nn.MSELoss()
        self.ce_loss = nn.CrossEntropyLoss()
        self.mae_loss = nn.L1Loss()
        self.loss_ae_log = []
        self.loss_color_log = []
        self.loss_brix_log = []

    def forward(self, img_hat, img, y_hat, y, z_hat, z):
        ae_loss = self.mse_loss(img_hat, img)
        color_loss = self.ce_loss(y_hat, y)
        brix_loss = self.mae_loss(z_hat, z)
        self.loss_ae_log.append(ae_loss.item())
        self.loss_color_log.append(color_loss.item())
        self.loss_brix_log.append(brix_loss.item())
        return ae_loss + self.alpha * color_loss + self.beta * brix_loss

    def clear_log(self):
        self.loss_ae_log = []
        self.loss_color_log = []
        self.loss_brix_log = []

#FIXME: è una metrica, non una loss, perché l'accuracy non è derivabile
class BrixColorHingeLoss(nn.Module):
    """
    This loss combines the accuracy for the color estimation with the mae for brix degree regression.
    The idea is to put two additional hinge losses to penalize the loss when it deverges from the minimum
    requirements set by the deliverable D2.3.
    """
    def __int__(self, alpha = 1, degree=1, color_hinge=0.8, brix_hinge=2.5):
        """
        The hinge losses are defined as:
        color_hinge_loss = max(0, -(log(color_accuracy) - log(color_hinge)))^degree
        brix_hinge_loss = max(0, -(brix_loss - brix_hinge))^degree
        :param degree: degree of the hinge losses
        :param color_hinge:
        :param brix_hinge:
        :return:
        """
        super().__int__()
        # accuracy loss
        self.alpha = alpha
        self.degree = degree
        self.color_hinge = color_hinge
        self.brix_hinge = brix_hinge
        self.ce_loss = nn.CrossEntropyLoss()
        self.mae_loss = nn.L1Loss()
        self.loss_color_log = []
        self.loss_brix_log = []

    def forward(self, y_hat, y, z_hat, z):
        color_loss = self.ce_loss(y_hat, y)
        brix_loss = self.mae_loss(z_hat, z)
        # FIXME: la linea qui sotto è sbagliata, perché la color_hinge è una misura di accuracy
        color_hinge_loss = max(0, -(color_loss - self.color_hinge))**self.degree
        brix_hinge_loss = max(0, -(brix_loss - self.brix_hinge))**self.degree
        self.loss_color_log.append(color_loss.item())
        self.loss_brix_log.append(brix_loss.item())
        return color_loss + self.alpha * brix_loss + color_hinge_loss + brix_hinge_loss