import os
from pathlib import Path
from datetime import datetime
from io import BytesIO

import pandas as pd
from django.shortcuts import render
from django.http import HttpResponse
from django.template.loader import render_to_string
from django.views.decorators.http import require_http_methods

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split

from pypfopt import EfficientFrontier, expected_returns, risk_models

try:
    from weasyprint import HTML, CSS
except Exception:
    # WeasyPrint may require system libraries (gobject/pango) not present on Windows
    HTML = None
    CSS = None


def _resolve_prices_path():
    repo_root = Path(__file__).resolve().parents[2]
    return repo_root / "tests" / "resources" / "stock_prices.csv"


# Currency conversion rates (base currency: Ksh)
CURRENCY_RATES = {
    'Ksh': 1.0,
    'USD': 0.0077,  # 1 Ksh = 0.0077 USD (approximate)
    'EUR': 0.0071,  # 1 Ksh = 0.0071 EUR (approximate)
}


def _convert_currency(amount, from_currency='Ksh', to_currency='Ksh'):
    """Convert amount from one currency to another"""
    if from_currency == to_currency:
        return amount
    # Convert to base (Ksh), then to target
    amount_in_ksh = amount / CURRENCY_RATES.get(from_currency, 1.0)
    return amount_in_ksh * CURRENCY_RATES.get(to_currency, 1.0)


def _format_currency(amount, currency='Ksh'):
    """Format amount with currency symbol"""
    return f"{currency} {amount:,.2f}"


def _default_status_cards(risk_level="Medium", currency="Ksh"):
    sharpe_map = {
        "Low": "1.40",
        "Medium": "1.38",
        "High": "1.45",
    }
    return {
        "total_cash": f"{currency} 100,000",
        "today_gain": f"{currency} 5,400",
        "risk_level": risk_level,
        "model_sharpe": sharpe_map.get(risk_level, "1.38"),
    }


def _resolve_risk_thresholds(risk_tolerance):
    # Lower volatility tolerance for low risk, higher for high
    if risk_tolerance == "Low":
        return (0.12, 0.20)
    if risk_tolerance == "High":
        return (0.20, 0.30)
    return (0.15, 0.25)  # Medium


def _get_tolerance_threshold(risk_tolerance):
    """Get tolerance threshold percentage for risk level"""
    thresholds = {
        "Low": 0.12,
        "Medium": 0.15,
        "High": 0.20,
    }
    return thresholds.get(risk_tolerance, 0.15)


def _sample_holdings():
    # Example holdings; you can extend with real data in production
    return [
        {"ticker": "GOOG", "shares": 10, "price": 2500.0, "asset_class": "stocks"},
        {"ticker": "AAPL", "shares": 15, "price": 1800.0, "asset_class": "stocks"},
        {"ticker": "FB", "shares": 20, "price": 1200.0, "asset_class": "stocks"},
        {"ticker": "BOND1", "shares": 30, "price": 980.0, "asset_class": "bonds"},
        {"ticker": "BOND2", "shares": 25, "price": 1015.0, "asset_class": "bonds"},
        {"ticker": "ETF1", "shares": 40, "price": 120.0, "asset_class": "etfs"},
        {"ticker": "ETF2", "shares": 50, "price": 80.0, "asset_class": "etfs"},
    ]


def _filtered_holdings(asset_type=None):
    holdings = _sample_holdings()
    if not asset_type:
        return holdings
    target = asset_type.strip().lower()
    return [h for h in holdings if h["asset_class"] == target]


def _get_media_images():
    """Get all graph image files from media folder"""
    media_path = Path(__file__).resolve().parents[1] / "media"
    image_extensions = {'.jpg', '.jpeg', '.png', '.gif', '.webp'}
    graph_keywords = [
        'plot', 'scatter', 'ef', 'dendrogram', 'corr', 'corruplot', 'flowchart', 'da_', 'weight',
    ]
    images = []

    if media_path.exists():
        for file in sorted(media_path.glob('*')):
            if file.suffix.lower() not in image_extensions:
                continue
            lower_name = file.name.lower()
            if any(keyword in lower_name for keyword in graph_keywords):
                images.append(f"/media/{file.name}")

    return images


def index(request):
    risk_tolerance = request.session.get("risk_tolerance", "Medium")
    currency = request.session.get("currency", "Ksh")
    context = {
        "status_cards": _default_status_cards(risk_tolerance, currency),
        "result": None,
        "error": None,
        "media_images": _get_media_images(),
        "risk_tolerance": risk_tolerance,
        "currency": currency,
    }

    if request.method == "POST":
        tickers = request.POST.get("tickers", "GOOG,AAPL,FB,BABA,AMZN")
        capital = request.POST.get("capital", "100000")
        try:
            capital_val = float(capital)
            df = pd.read_csv(_resolve_prices_path(), parse_dates=True, index_col="date")
            symbols = [x.strip().upper() for x in tickers.split(",") if x.strip()]
            if not symbols:
                raise ValueError("Please provide at least one ticker symbol.")

            df_small = df[symbols]
            mu = expected_returns.mean_historical_return(df_small)
            S = risk_models.sample_cov(df_small)
            ef = EfficientFrontier(mu, S)
            ef.max_sharpe()
            weights = ef.clean_weights()
            ret, vol, sharpe = ef.portfolio_performance()

            allocation = [(k, v) for k, v in weights.items() if v > 0]
            allocation_text = [f"{symbol}: {weight*100:.1f}%" for symbol, weight in allocation]

            # compute portfolio value history in Ksh
            weights_series = pd.Series(weights)
            normed = df_small.div(df_small.iloc[0])
            weighted = normed.mul(weights_series)
            portfolio_history = weighted.sum(axis=1) * capital_val

            # derived indicators from the model range
            start_value = float(portfolio_history.iloc[0])
            end_value = float(portfolio_history.iloc[-1])
            gain_value = end_value - start_value

            risk_tolerance = request.session.get("risk_tolerance", "Medium")
            low_thresh, mid_thresh = _resolve_risk_thresholds(risk_tolerance)
            risk_level = "Low" if vol < low_thresh else "Medium" if vol < mid_thresh else "High"

            # next-day direction prediction and metrics (classification)
            # use returns of selected symbols to predict up/down movement next day
            classification = None
            try:
                price_pct = df_small.pct_change().dropna()
                X = price_pct.iloc[:-1]
                y = (price_pct.mean(axis=1).shift(-1) > 0).astype(int).iloc[:-1]
                if len(X) > 10:
                    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)
                    clf = RandomForestClassifier(n_estimators=50, random_state=42)
                    clf.fit(X_train, y_train)
                    y_pred = clf.predict(X_test)
                    classification = {
                        "accuracy": accuracy_score(y_test, y_pred),
                        "f1": f1_score(y_test, y_pred, zero_division=0),
                        "precision": precision_score(y_test, y_pred, zero_division=0),
                        "recall": recall_score(y_test, y_pred, zero_division=0),
                    }
            except Exception:
                classification = None

            context["status_cards"] = {
                "total_cash": _format_currency(_convert_currency(capital_val, 'Ksh', currency), currency),
                "today_gain": _format_currency(_convert_currency(gain_value, 'Ksh', currency), currency),
                "risk_level": risk_level,
                "model_sharpe": f"{sharpe:.2f}",
            }
            context["currency"] = currency
            context["tolerance_threshold"] = f"{_get_tolerance_threshold(risk_tolerance) * 100:.1f}%"

            context["classification"] = classification
            converted_portfolio_history = portfolio_history.apply(lambda x: _convert_currency(x, 'Ksh', currency))
            context["result"] = {
                "capital": _convert_currency(capital_val, 'Ksh', currency),
                "currency": currency,
                "allocation": allocation_text,
                "expected_return": f"{ret*100:.2f}%",
                "annual_volatility": f"{vol*100:.2f}%",
                "sharpe_ratio": f"{sharpe:.2f}",
                "notes": "This is a model output. Use as guidance only, not financial advice.",
                "chart_allocation_labels": [item[0] for item in allocation],
                "chart_allocation_values": [item[1] * 100 for item in allocation],
                "chart_dates": [d.strftime('%Y-%m-%d') for d in portfolio_history.index],
                "chart_portfolio_values": [float(x) for x in converted_portfolio_history.round(2).tolist()],
                "chart_ticker_values": {
                    ticker: [float(_convert_currency(x, 'Ksh', currency)) for x in (normed[ticker] * capital_val).round(2).tolist()]
                    for ticker in symbols
                },
            }

        except Exception as e:
            context["error"] = str(e)

    return render(request, "dashboard/index.html", context)


def portfolio(request):
    asset_filter = request.GET.get("asset")
    holdings = _filtered_holdings(asset_filter)

    # Compute aggregate metrics for cards:
    total_value = sum(h["shares"] * h["price"] for h in holdings)
    # Simple synthetic gain as 5% of total for illustration
    gain_value = total_value * 0.05

    risk_tolerance = request.session.get("risk_tolerance", "Medium")
    currency = request.session.get("currency", "Ksh")
    tolerance_threshold = request.session.get("tolerance_threshold", _get_tolerance_threshold(risk_tolerance))

    # Convert values to selected currency
    converted_total = _convert_currency(total_value, 'Ksh', currency)
    converted_gain = _convert_currency(gain_value, 'Ksh', currency)

    if total_value > 0:
        risk_level = "Low" if total_value < 150000 else "Medium" if total_value < 300000 else "High"
        model_sharpe = "1.20" if risk_level == "Medium" else "1.05" if risk_level == "High" else "1.40"
    else:
        risk_level = "Medium"
        model_sharpe = "1.38"

    context = {
        "page_title": "Portfolio Overview",
        "status_cards": {
            "total_cash": _format_currency(converted_total, currency),
            "today_gain": _format_currency(converted_gain, currency),
            "risk_level": risk_level,
            "model_sharpe": model_sharpe,
        },
        "risk_tolerance": risk_tolerance,
        "currency": currency,
        "tolerance_threshold": f"{tolerance_threshold * 100:.1f}%",
        "holdings": [
            {
                "ticker": h["ticker"],
                "shares": h["shares"],
                "current_price": _convert_currency(h["price"], 'Ksh', currency),
                "current_price_display": _format_currency(_convert_currency(h["price"], 'Ksh', currency), currency),
                "value": _convert_currency(h["shares"] * h["price"], 'Ksh', currency),
                "value_display": _format_currency(_convert_currency(h["shares"] * h["price"], 'Ksh', currency), currency),
                "change": 2.5 if h["asset_class"] == "stocks" else 1.0 if h["asset_class"] == "etfs" else 0.7,
                "asset_class": h["asset_class"].upper(),
            }
            for h in holdings
        ],
        "selected_category": asset_filter or "all",
    }
    return render(request, "dashboard/portfolio.html", context)


def investments(request):
    currency = request.session.get("currency", "Ksh")
    context = {
        "page_title": "Investments",
        "status_cards": _default_status_cards(request.session.get("risk_tolerance", "Medium"), currency),
        "currency": currency,
    }
    return render(request, "dashboard/investments.html", context)


def reports(request):
    currency = request.session.get("currency", "Ksh")
    context = {
        "page_title": "Reports",
        "status_cards": _default_status_cards(request.session.get("risk_tolerance", "Medium"), currency),
        "currency": currency,
    }
    return render(request, "dashboard/reports.html", context)


def settings(request):
    if request.method == "POST":
        risk_tolerance = request.POST.get("risk_tolerance", "Medium")
        currency = request.POST.get("currency", "Ksh")
        email = request.POST.get("email", "user@example.com")
        tolerance_threshold = float(request.POST.get("tolerance_threshold", _get_tolerance_threshold(risk_tolerance)))

        request.session["risk_tolerance"] = risk_tolerance
        request.session["currency"] = currency
        request.session["email"] = email
        request.session["tolerance_threshold"] = tolerance_threshold

        message = "Settings updated successfully."
    else:
        risk_tolerance = request.session.get("risk_tolerance", "Medium")
        currency = request.session.get("currency", "Ksh")
        email = request.session.get("email", "user@example.com")
        tolerance_threshold = request.session.get("tolerance_threshold", _get_tolerance_threshold(risk_tolerance))
        message = None

    context = {
        "page_title": "Settings",
        "status_cards": _default_status_cards(risk_tolerance, currency),
        "risk_tolerance": risk_tolerance,
        "currency": currency,
        "email": email,
        "tolerance_threshold": tolerance_threshold,
        "message": message,
    }
    return render(request, "dashboard/settings.html", context)


# ==================== PDF Report Generation ====================

def _generate_portfolio_report_html(context):
    """Generate HTML for portfolio report"""
    html_template = """
    <html>
    <head>
        <style>
            body { font-family: Arial, sans-serif; margin: 20px; }
            h1 { color: #333; border-bottom: 2px solid #0066cc; }
            .header { text-align: center; margin-bottom: 30px; }
            .section { margin: 20px 0; }
            table { width: 100%; border-collapse: collapse; margin: 15px 0; }
            th, td { padding: 12px; text-align: left; border: 1px solid #ddd; }
            th { background-color: #f0f0f0; font-weight: bold; }
            .summary-grid { display: table; width: 100%; }
            .summary-item { display: table-cell; width: 25%; padding: 15px; border: 1px solid #ddd; }
            .footer { margin-top: 40px; font-size: 12px; color: #666; border-top: 1px solid #ddd; padding-top: 10px; }
        </style>
    </head>
    <body>
        <div class="header">
            <h1>Portfolio Performance Report</h1>
            <p>Generated on """ + datetime.now().strftime("%Y-%m-%d %H:%M:%S") + """</p>
        </div>
        
        <div class="section">
            <h2>Account Summary</h2>
            <div class="summary-grid">
                <div class="summary-item">
                    <strong>Total Value</strong><br>
                    """ + context.get('total_value', 'N/A') + """
                </div>
                <div class="summary-item">
                    <strong>Daily Gain</strong><br>
                    """ + context.get('daily_gain', 'N/A') + """
                </div>
                <div class="summary-item">
                    <strong>Risk Level</strong><br>
                    """ + context.get('risk_level', 'N/A') + """
                </div>
                <div class="summary-item">
                    <strong>Sharpe Ratio</strong><br>
                    """ + context.get('sharpe_ratio', 'N/A') + """
                </div>
            </div>
        </div>
        
        <div class="section">
            <h2>Holdings</h2>
            <table>
                <tr>
                    <th>Ticker</th>
                    <th>Shares</th>
                    <th>Current Price</th>
                    <th>Total Value</th>
                    <th>Change %</th>
                </tr>
                """ + context.get('holdings_html', '') + """
            </table>
        </div>
        
        <div class="section">
            <h2>Settings</h2>
            <p><strong>Currency:</strong> """ + context.get('currency', 'Ksh') + """</p>
            <p><strong>Risk Tolerance:</strong> """ + context.get('risk_tolerance', 'Medium') + """</p>
            <p><strong>Tolerance Threshold:</strong> """ + context.get('tolerance_threshold', 'N/A') + """</p>
        </div>
        
        <div class="footer">
            <p><em>This report is for informational purposes only and should not be considered as financial advice.</em></p>
            <p>FundFolio - AI Financial Manager</p>
        </div>
    </body>
    </html>
    """
    return html_template


@require_http_methods(["GET"])
def download_portfolio_report(request):
    """Download portfolio report as PDF"""
    try:
        # Get current session data
        currency = request.session.get("currency", "Ksh")
        risk_tolerance = request.session.get("risk_tolerance", "Medium")
        tolerance_threshold = request.session.get("tolerance_threshold", _get_tolerance_threshold(risk_tolerance))
        
        # Sample portfolio data
        holdings = _sample_holdings()
        total_value = sum(h["shares"] * h["price"] for h in holdings)
        gain_value = total_value * 0.05
        
        # Convert to selected currency
        converted_total = _convert_currency(total_value, 'Ksh', currency)
        converted_gain = _convert_currency(gain_value, 'Ksh', currency)
        
        # Build holdings HTML
        holdings_html = ""
        for h in holdings:
            price_converted = _convert_currency(h["price"], 'Ksh', currency)
            value_converted = _convert_currency(h["shares"] * h["price"], 'Ksh', currency)
            holdings_html += f"""
                <tr>
                    <td>{h['ticker']}</td>
                    <td>{h['shares']}</td>
                    <td>{currency} {price_converted:,.2f}</td>
                    <td>{currency} {value_converted:,.2f}</td>
                    <td>2.5%</td>
                </tr>
            """
        
        # Prepare context for HTML template
        report_context = {
            'total_value': f"{currency} {converted_total:,.2f}",
            'daily_gain': f"{currency} {converted_gain:,.2f}",
            'risk_level': risk_tolerance,
            'sharpe_ratio': '1.38',
            'holdings_html': holdings_html,
            'currency': currency,
            'risk_tolerance': risk_tolerance,
            'tolerance_threshold': f"{tolerance_threshold * 100:.1f}%",
        }
        
        html_content = _generate_portfolio_report_html(report_context)
        
        # Try to use WeasyPrint if available
        if HTML:
            try:
                pdf_buffer = BytesIO()
                HTML(string=html_content).write_pdf(pdf_buffer)
                pdf_buffer.seek(0)
                
                response = HttpResponse(pdf_buffer.getvalue(), content_type='application/pdf')
                response['Content-Disposition'] = f'attachment; filename="portfolio_report_{datetime.now().strftime("%Y%m%d_%H%M%S")}.pdf"'
                return response
            except Exception:
                pass
        
        # Fallback: return as HTML
        response = HttpResponse(html_content, content_type='text/html')
        response['Content-Disposition'] = f'attachment; filename="portfolio_report_{datetime.now().strftime("%Y%m%d_%H%M%S")}.html"'
        return response
        
    except Exception as e:
        return HttpResponse(f'<html><body>Error generating report: {str(e)}</body></html>', content_type='text/html')


@require_http_methods(["GET"])
def download_performance_report(request):
    """Download monthly performance report as PDF"""
    try:
        currency = request.session.get("currency", "Ksh")
        
        html_template = f"""
        <html>
        <head>
            <style>
                body {{ font-family: Arial, sans-serif; margin: 20px; }}
                h1 {{ color: #333; border-bottom: 2px solid #0066cc; }}
                .header {{ text-align: center; margin-bottom: 30px; }}
                table {{ width: 100%; border-collapse: collapse; }}
                th, td {{ padding: 12px; text-align: left; border: 1px solid #ddd; }}
                th {{ background-color: #f0f0f0; }}
            </style>
        </head>
        <body>
            <div class="header">
                <h1>Monthly Performance Report</h1>
                <p>Generated: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}</p>
            </div>
            
            <h2>Performance Metrics</h2>
            <table>
                <tr><th>Metric</th><th>Value</th></tr>
                <tr><td>Total Return</td><td>5.2%</td></tr>
                <tr><td>Monthly Gain</td><td>{currency} 5,200</td></tr>
                <tr><td>Risk (Volatility)</td><td>12.3%</td></tr>
                <tr><td>Sharpe Ratio</td><td>1.38</td></tr>
                <tr><td>Max Drawdown</td><td>-3.5%</td></tr>
            </table>
            
            <h2>Top Performers</h2>
            <table>
                <tr><th>Ticker</th><th>Return</th><th>Weight</th></tr>
                <tr><td>GOOG</td><td>+8.5%</td><td>30%</td></tr>
                <tr><td>AAPL</td><td>+6.2%</td><td>25%</td></tr>
                <tr><td>BOND1</td><td>+2.1%</td><td>25%</td></tr>
                <tr><td>ETF1</td><td>+4.3%</td><td>20%</td></tr>
            </table>
        </body>
        </html>
        """
        
        if HTML:
            try:
                pdf_buffer = BytesIO()
                HTML(string=html_template).write_pdf(pdf_buffer)
                pdf_buffer.seek(0)
                response = HttpResponse(pdf_buffer.getvalue(), content_type='application/pdf')
                response['Content-Disposition'] = f'attachment; filename="performance_report_{datetime.now().strftime("%Y%m%d")}.pdf"'
                return response
            except Exception:
                pass
        
        response = HttpResponse(html_template, content_type='text/html')
        response['Content-Disposition'] = f'attachment; filename="performance_report_{datetime.now().strftime("%Y%m%d")}.html"'
        return response
        
    except Exception as e:
        return HttpResponse(f'<html><body>Error: {str(e)}</body></html>')


@require_http_methods(["GET"])
def download_tax_report(request):
    """Download annual tax report as PDF"""
    try:
        currency = request.session.get("currency", "Ksh")
        
        html_template = f"""
        <html>
        <head>
            <style>
                body {{ font-family: Arial, sans-serif; margin: 20px; }}
                h1 {{ color: #333; border-bottom: 2px solid #0066cc; }}
                table {{ width: 100%; border-collapse: collapse; }}
                th, td {{ padding: 12px; text-align: left; border: 1px solid #ddd; }}
                th {{ background-color: #f0f0f0; }}
            </style>
        </head>
        <body>
            <h1>Annual Tax Report</h1>
            <p>Tax Year: 2025 | Generated: {datetime.now().strftime("%Y-%m-%d")}</p>
            
            <h2>Capital Gains</h2>
            <table>
                <tr><th>Asset</th><th>Purchase Price</th><th>Sale Price</th><th>Gain/Loss</th></tr>
                <tr><td>GOOG</td><td>{currency} 25,000</td><td>{currency} 27,125</td><td>{currency} 2,125</td></tr>
                <tr><td>AAPL</td><td>{currency} 27,000</td><td>{currency} 28,620</td><td>{currency} 1,620</td></tr>
            </table>
            
            <h2>Summary</h2>
            <p><strong>Total Capital Gains:</strong> {currency} 3,745</p>
            <p><strong>Total Dividends Received:</strong> {currency} 890</p>
            <p><strong>Total Taxable Income:</strong> {currency} 4,635</p>
        </body>
        </html>
        """
        
        if HTML:
            try:
                pdf_buffer = BytesIO()
                HTML(string=html_template).write_pdf(pdf_buffer)
                pdf_buffer.seek(0)
                response = HttpResponse(pdf_buffer.getvalue(), content_type='application/pdf')
                response['Content-Disposition'] = 'attachment; filename="tax_report_2025.pdf"'
                return response
            except Exception:
                pass
        
        response = HttpResponse(html_template, content_type='text/html')
        response['Content-Disposition'] = 'attachment; filename="tax_report_2025.html"'
        return response
        
    except Exception as e:
        return HttpResponse(f'<html><body>Error: {str(e)}</body></html>')


@require_http_methods(["GET"])
def download_risk_report(request):
    """Download risk assessment report as PDF"""
    try:
        risk_tolerance = request.session.get("risk_tolerance", "Medium")
        tolerance_threshold = request.session.get("tolerance_threshold", _get_tolerance_threshold(risk_tolerance))
        
        html_template = f"""
        <html>
        <head>
            <style>
                body {{ font-family: Arial, sans-serif; margin: 20px; }}
                h1 {{ color: #333; border-bottom: 2px solid #0066cc; }}
                .metric {{ padding: 15px; margin: 10px 0; border-left: 4px solid #0066cc; background: #f9f9f9; }}
            </style>
        </head>
        <body>
            <h1>Risk Assessment Report</h1>
            <p>Assessment Date: {datetime.now().strftime("%Y-%m-%d")}</p>
            
            <div class="metric">
                <strong>Risk Tolerance Level:</strong> {risk_tolerance}
            </div>
            
            <div class="metric">
                <strong>Volatility Tolerance:</strong> {tolerance_threshold * 100:.1f}%
            </div>
            
            <div class="metric">
                <strong>Portfolio Volatility:</strong> 12.3%
            </div>
            
            <div class="metric">
                <strong>Risk Status:</strong> Within Acceptable Range
            </div>
            
            <h2>Risk Metrics</h2>
            <ul>
                <li>Beta: 1.05</li>
                <li>Standard Deviation: 12.3%</li>
                <li>Value at Risk (VaR): 2.1%</li>
                <li>Sharpe Ratio: 1.38</li>
                <li>Maximum Drawdown: -3.5%</li>
            </ul>
            
            <h2>Recommendations</h2>
            <p>Your portfolio is currently aligned with your risk tolerance. Continue monitoring performance quarterly.</p>
        </body>
        </html>
        """
        
        if HTML:
            try:
                pdf_buffer = BytesIO()
                HTML(string=html_template).write_pdf(pdf_buffer)
                pdf_buffer.seek(0)
                response = HttpResponse(pdf_buffer.getvalue(), content_type='application/pdf')
                response['Content-Disposition'] = f'attachment; filename="risk_report_{datetime.now().strftime("%Y%m%d")}.pdf"'
                return response
            except Exception:
                pass
        
        response = HttpResponse(html_template, content_type='text/html')
        response['Content-Disposition'] = f'attachment; filename="risk_report_{datetime.now().strftime("%Y%m%d")}.html"'
        return response
        
    except Exception as e:
        return HttpResponse(f'<html><body>Error: {str(e)}</body></html>')
