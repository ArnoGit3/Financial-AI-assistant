from django.db import models
from django.contrib.auth.models import User


class UserSettings(models.Model):
    CURRENCY_CHOICES = [
        ('Ksh', 'Kenyan Shilling'),
        ('USD', 'US Dollar'),
        ('EUR', 'Euro'),
    ]
    
    RISK_TOLERANCE_CHOICES = [
        ('Low', 'Low Risk'),
        ('Medium', 'Medium Risk'),
        ('High', 'High Risk'),
    ]
    
    user = models.OneToOneField(User, on_delete=models.CASCADE, null=True, blank=True)
    email = models.EmailField(default='user@example.com')
    currency = models.CharField(max_length=10, choices=CURRENCY_CHOICES, default='Ksh')
    risk_tolerance = models.CharField(max_length=10, choices=RISK_TOLERANCE_CHOICES, default='Medium')
    tolerance_threshold = models.FloatField(default=0.20, help_text="Volatility tolerance threshold")
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)
    
    class Meta:
        verbose_name_plural = "User Settings"
    
    def __str__(self):
        return f"Settings for {self.email}"


class CurrencyRate(models.Model):
    """Store currency exchange rates"""
    from_currency = models.CharField(max_length=10)
    to_currency = models.CharField(max_length=10)
    rate = models.FloatField()
    updated_at = models.DateTimeField(auto_now=True)
    
    class Meta:
        unique_together = ('from_currency', 'to_currency')
    
    def __str__(self):
        return f"{self.from_currency} to {self.to_currency}: {self.rate}"


class PortfolioSnapshot(models.Model):
    """Store portfolio snapshots for reports"""
    user_email = models.EmailField()
    total_value = models.FloatField()
    daily_gain = models.FloatField()
    risk_level = models.CharField(max_length=20)
    sharpe_ratio = models.FloatField()
    currency = models.CharField(max_length=10, default='Ksh')
    snapshot_date = models.DateTimeField(auto_now_add=True)
    report_data = models.JSONField(default=dict, blank=True)
    
    class Meta:
        ordering = ['-snapshot_date']
    
    def __str__(self):
        return f"Portfolio {self.user_email} - {self.snapshot_date}"
