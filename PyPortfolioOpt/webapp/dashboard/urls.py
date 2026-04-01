from django.urls import path
from . import views

urlpatterns = [
    path("", views.index, name="index"),
    path("portfolio/", views.portfolio, name="portfolio"),
    path("investments/", views.investments, name="investments"),
    path("reports/", views.reports, name="reports"),
    path("settings/", views.settings, name="settings"),
    # PDF Download endpoints
    path("reports/download/portfolio/", views.download_portfolio_report, name="download_portfolio_report"),
    path("reports/download/performance/", views.download_performance_report, name="download_performance_report"),
    path("reports/download/tax/", views.download_tax_report, name="download_tax_report"),
    path("reports/download/risk/", views.download_risk_report, name="download_risk_report"),
]
